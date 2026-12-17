"""Cut each full-session recording down to the participant's Cinderella retelling.

The cleaned transcripts only contain the participant's words from the Cinderella
section, but the audio files are whole sessions. CHAT transcripts have a timestamp
after each utterance (start_end in milliseconds), so we use those to cut the same
utterances out of the audio. The utterances are picked with the same rules as
clean_transcripts.py, so the audio and the text cover the same speech.

    data/transcripts/<key>.cha + data/audio/<key>.mp3  ->  data/audio_cinderella/<key>.wav

Run with --check first: it writes no audio and prints a table (matching audio file,
how many utterances have timestamps, time range, words per minute) so you can spot
transcripts that don't line up with their audio.

--mode concat (default) keeps only the participant's utterances with a short silence
between them. --mode span keeps one continuous piece from the first to the last
participant utterance, which also includes anything the examiner says in between.

Needs ffmpeg. Output is 16 kHz mono wav.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import clean_transcripts as ct
import config

TIMESTAMP = re.compile(r"(\d+)_(\d+)")


def utterance_times(u):
    """(start, end) in seconds from the timestamp(s) in one utterance, or None."""
    pairs = [(int(a), int(b)) for a, b in TIMESTAMP.findall(u["text"])
             if int(b) > int(a) and int(b) - int(a) < 300_000]       # ignore anything over 5 minutes
    if not pairs:
        return None
    return min(a for a, _ in pairs) / 1000, max(b for _, b in pairs) / 1000


def plan(path, a):
    """Work out which (start, end) segments to cut for one transcript.

    An utterance without its own timestamp is placed in the gap between the nearest
    timestamped utterances before and after it, as long as that gap is at most
    --max-fill seconds. Otherwise its audio is left out (and --check reports it).
    """
    text = ct.load_text(path)
    utts = ct.parse_chat(text)
    timed = [utterance_times(u) for u in utts]

    # word count per participant utterance in the Cinderella section; ones that
    # clean to nothing (just a gesture or a filler) don't need audio
    words = {i: len(ct.clean_utterance(u["text"]).split()) for i, u in enumerate(utts)
             if u["speaker"] == a.speaker and ct.gem_matches(u["gem"], a.gem_pattern, a.exclude_pattern)}
    target = [i for i, n in words.items() if n > 0]

    times, n_own, n_filled, missing_words = [], 0, 0, 0
    for i in target:
        t = timed[i]
        if t:
            n_own += 1
        else:
            prev_end = next((timed[j][1] for j in range(i - 1, -1, -1) if timed[j]), None)
            next_start = next((timed[j][0] for j in range(i + 1, len(utts)) if timed[j]), None)
            if prev_end is not None and next_start is not None and 0 < next_start - prev_end <= a.max_fill:
                t = (prev_end, next_start)
                n_filled += 1
        if t:
            times.append(t)
        else:
            missing_words += words[i]

    # pad each utterance a little and merge ones that are close together
    segments = []
    for start, end in sorted(times):
        start, end = max(0.0, start - a.pad), end + a.pad
        if segments and start - segments[-1][1] <= a.merge_gap:
            segments[-1][1] = max(segments[-1][1], end)
        else:
            segments.append([start, end])
    if a.mode == "span" and segments:
        segments = [[segments[0][0], segments[-1][1]]]

    n_words = len(ct.process_transcript(text, a.gem_pattern, a.exclude_pattern, a.speaker).split())
    return {"n_utts": len(target), "n_timed": n_own, "n_filled": n_filled,
            "n_missing": len(target) - n_own - n_filled, "missing_words": missing_words,
            "segments": segments, "words": n_words}


def find_audio(key, audio_files):
    """Audio file whose name matches the transcript's (exact match first)."""
    k = key.lower()
    exact = [p for p in audio_files if p.stem.lower() == k]
    if exact:
        return exact[0]
    close = [p for p in audio_files if p.stem.lower().startswith(k) or k in p.stem.lower()]
    return close[0] if len(close) == 1 else None


def ffmpeg(*args):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], capture_output=True, text=True)
    if r.returncode:
        sys.exit("ffmpeg failed:\n" + r.stderr[-600:])


def cut(audio, segments, out, gap):
    """Cut the segments out of `audio` and join them with `gap` seconds of silence."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        parts = []
        for i, (start, end) in enumerate(segments):
            p = tmp / f"seg{i:04d}.wav"
            ffmpeg("-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(audio), "-ac", "1", "-ar", "16000", str(p))
            parts.append(p)

        silence = tmp / "silence.wav"
        if len(parts) > 1 and gap > 0:
            ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", str(gap), str(silence))
        lines = []
        for i, p in enumerate(parts):
            if i and gap > 0:
                lines.append(f"file '{silence}'")
            lines.append(f"file '{p}'")
        playlist = tmp / "list.txt"
        playlist.write_text("\n".join(lines) + "\n")

        Path(out).parent.mkdir(parents=True, exist_ok=True)
        ffmpeg("-f", "concat", "-safe", "0", "-i", str(playlist), "-c", "copy", str(out))


def problem_note(p, wpm, audio):
    """Short warning for the --check table, or '' if the transcript looks fine."""
    notes = []
    if p["n_utts"] == 0:
        notes.append("no participant speech in the Cinderella section")
    elif p["n_timed"] == 0:
        notes.append("no timestamps (use the .cha file)")
    elif p["missing_words"] > max(3, 0.03 * p["words"]):
        notes.append(f"{p['missing_words']} words have no usable timestamp")
    elif not 20 <= wpm <= 300:
        notes.append(f"{wpm} words/min, check the audio match")
    if audio is None:
        notes.append("no matching audio file")
    return "; ".join(notes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", default=str(config.TRANSCRIPTS_DIR))
    ap.add_argument("--audio", default=str(config.AUDIO_DIR))
    ap.add_argument("--out", default=str(config.AUDIO_CUT_DIR))
    ap.add_argument("--mode", choices=["concat", "span"], default="concat")
    ap.add_argument("--check", action="store_true", help="print the plan, write no audio")
    ap.add_argument("--speaker", default="PAR")
    ap.add_argument("--gem-pattern", default=ct.GEM_PATTERN)
    ap.add_argument("--exclude-pattern", default=ct.EXCLUDE_PATTERN)
    ap.add_argument("--pad", type=float, default=0.15, help="seconds kept on each side of an utterance")
    ap.add_argument("--merge-gap", type=float, default=0.5, help="merge utterances closer than this (seconds)")
    ap.add_argument("--gap", type=float, default=0.4, help="silence between joined utterances (seconds)")
    ap.add_argument("--max-fill", type=float, default=20.0,
                    help="largest gap (seconds) used to place an utterance that has no timestamp")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    tdir, adir = Path(a.transcripts), Path(a.audio)
    files = ct.pick_one_per_recording([p for p in tdir.iterdir() if p.suffix.lower() in {".cha", ".txt", ".pdf"}]) \
        if tdir.is_dir() else []
    files = files[:a.limit] if a.limit else files
    if not files:
        sys.exit(f"No transcripts found in {tdir}")
    audio_files = sorted(p for p in adir.iterdir() if p.suffix.lower() in config.AUDIO_EXTS) if adir.is_dir() else []
    if not a.check and not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found. Install it (brew install ffmpeg) or run with --check.")

    n_problems = made = 0
    print(f"{'transcript':<26}{'audio':<26}{'utts':>5}{'timed':>6}{'filled':>7}{'start':>8}{'end':>8}"
          f"{'speech s':>9}{'words':>6}{'wpm':>5}")
    for f in files:
        key = ct.base_name(f)
        p = plan(f, a)
        audio = find_audio(key, audio_files)
        segs = p["segments"]
        speech = sum(e - s for s, e in segs)
        wpm = round(p["words"] / (speech / 60)) if speech else 0
        note = problem_note(p, wpm, audio)
        n_problems += bool(note)
        print(f"{f.name[:25]:<26}{(audio.name[:24] if audio else '-'):<26}{p['n_utts']:>5}{p['n_timed']:>6}"
              f"{p['n_filled']:>7}{(segs[0][0] if segs else 0):>8.1f}{(segs[-1][1] if segs else 0):>8.1f}"
              f"{speech:>9.1f}{p['words']:>6}{wpm:>5}" + (f"  <- {note}" if note else ""))

        out = Path(a.out) / f"{key}.wav"
        if a.check or not segs or audio is None or (out.exists() and not a.overwrite):
            continue
        cut(audio, segs, out, a.gap)
        made += 1

    if a.check:
        print(f"\nCheck only, no audio written. {n_problems} file(s) flagged with <-.")
    else:
        print(f"\nWrote {made} trimmed recording(s) to {a.out}. {n_problems} file(s) flagged with <-.")


if __name__ == "__main__":
    main()
