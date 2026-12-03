#!/usr/bin/env python3
"""Stage: cut each long recording down to the participant's Cinderella retelling.

Why: the human transcripts (cleaned/) contain ONLY the participant's (PAR) words inside the Cinderella section,
but the audio is the whole session. If Whisper hears the whole session its transcript cannot be compared with
the human one (and it takes very long). This script uses the media timestamps that CHAT transcripts carry
after each utterance (the  12345_67890  numbers = start_end in milliseconds) to cut exactly the same part.

Utterances without a timestamp are placed between their timestamped neighbours (see --max-fill).
It reuses transcription_script.py (the same section / speaker rules that make cleaned/), so audio and text are
selected by identical logic.   transcripts/<name>.pdf|cha  +  audio/<name>.wav|mp3  ->  audio_cinderella/<name>.wav

  --mode concat (default)  keep only the participant's utterances, joined with a short silence. Matches the
                           participant-only human transcript, so examiner speech cannot create fake insertions.
  --mode span              one continuous cut from the first to the last participant utterance (natural audio,
                           but includes any examiner interjections inside the section).

ALWAYS run  python trim_audio.py --check  first. It makes no audio, and shows for every transcript: the matching
audio file, how many utterances have timestamps, the time range, and words-per-minute as a sanity check
(a retelling is typically 40-200 wpm; far outside that means wrong audio or wrong timestamps).

Needs ffmpeg (brew install ffmpeg). Output is 16 kHz mono wav (also keeps files under the 25 MB API limit).
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import Other.config as config
import Other.transcription_script as ts        # load_text, parse_chat, gem_matches, process_transcript, base_name

AUDIO_CUT_DIR = getattr(config, "AUDIO_CUT_DIR", config.ROOT / "audio_cinderella")
TS = re.compile(r"(\d+)_(\d+)")


def utterance_times(u):
    """(start_s, end_s) from the media bullet(s) in one CHAT utterance, or None."""
    pairs = [(int(a), int(b)) for a, b in TS.findall(u["text"]) if int(b) > int(a) and int(b) - int(a) < 300_000]
    return (min(a for a, _ in pairs) / 1000, max(b for _, b in pairs) / 1000) if pairs else None


def plan(path, a):
    """Segments (start, end) in seconds for one transcript, plus counts for the --check report.

    A participant utterance with no timestamp of its own is placed in the gap between the nearest timestamped
    utterances before and after it (any speaker), if that gap is at most --max-fill seconds. Otherwise its audio
    is missing from the cut and the --check report says so.
    """
    text = ts.load_text(path)
    utts = ts.parse_chat(text)
    timed = [utterance_times(u) for u in utts]
    # utterances that survive cleaning with at least one word (gestures / fillers alone need no audio)
    nwords = {i: len(ts.clean_utterance(u["text"]).split()) for i, u in enumerate(utts)
              if u["speaker"] == a.speaker and ts.gem_matches(u["gem"], a.gem_pattern, a.exclude_pattern)}
    target = [i for i, n in nwords.items() if n > 0]
    times, n_own, n_filled, missing_words = [], 0, 0, 0
    for i in target:
        t = timed[i]
        if t:
            n_own += 1
        else:
            prev_end = next((timed[j][1] for j in range(i - 1, -1, -1) if timed[j]), None)
            next_start = next((timed[j][0] for j in range(i + 1, len(utts)) if timed[j]), None)
            if prev_end is not None and next_start is not None and 0 < next_start - prev_end <= a.max_fill:
                t, n_filled = (prev_end, next_start), n_filled + 1
        if t:
            times.append(t)
        elif not timed[i]:
            missing_words += nwords[i]
    words = len(ts.process_transcript(text, a.gem_pattern, a.exclude_pattern, a.speaker).split())
    segs = []
    for s_, e_ in sorted(times):
        s_, e_ = max(0.0, s_ - a.pad), e_ + a.pad
        if segs and s_ - segs[-1][1] <= a.merge_gap:
            segs[-1][1] = max(segs[-1][1], e_)
        else:
            segs.append([s_, e_])
    if a.mode == "span" and segs:
        segs = [[segs[0][0], segs[-1][1]]]
    return {"n_utts": len(target), "n_timed": n_own, "n_filled": n_filled,
            "n_missing": len(target) - n_own - n_filled, "missing_words": missing_words, "segments": segs, "words": words}


def find_audio(key, audio_files):
    k = key.lower()
    exact = [p for p in audio_files if p.stem.lower() == k]
    if exact:
        return exact[0]
    near = [p for p in audio_files if p.stem.lower().startswith(k) or k in p.stem.lower()]
    return near[0] if len(near) == 1 else None


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit("ffmpeg failed: " + " ".join(cmd[:6]) + " ...\n" + r.stderr[-600:])


def cut(audio, segments, out, gap):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        parts = []
        for i, (s, e) in enumerate(segments):
            p = tmp / f"seg{i:04d}.wav"
            run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{s:.3f}", "-t", f"{e - s:.3f}", "-i", str(audio),
                 "-ac", "1", "-ar", "16000", str(p)])
            parts.append(p)
        lines = []
        if len(parts) > 1 and gap > 0:
            sil = tmp / "sil.wav"
            run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                 "-t", str(gap), str(sil)])
        for i, p in enumerate(parts):
            if i and gap > 0:
                lines.append(f"file '{sil}'")
            lines.append(f"file '{p}'")
        lst = tmp / "list.txt"
        lst.write_text("\n".join(lines) + "\n")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", default=str(config.TRANSCRIPTS_DIR))
    ap.add_argument("--audio", default=str(config.AUDIO_DIR))
    ap.add_argument("--out", default=str(AUDIO_CUT_DIR))
    ap.add_argument("--mode", choices=["concat", "span"], default="concat")
    ap.add_argument("--check", action="store_true", help="report what would be cut; make no audio")
    ap.add_argument("--speaker", default="PAR")
    ap.add_argument("--gem-pattern", default=ts.DEFAULT_GEM_PATTERN)
    ap.add_argument("--exclude-pattern", default=ts.DEFAULT_EXCLUDE_PATTERN)
    ap.add_argument("--pad", type=float, default=0.15, help="seconds kept around each utterance")
    ap.add_argument("--merge-gap", type=float, default=0.5, help="merge utterances closer than this (s)")
    ap.add_argument("--gap", type=float, default=0.4, help="silence inserted between joined utterances (s)")
    ap.add_argument("--max-fill", type=float, default=20.0,
                    help="longest gap (s) between timestamped neighbours used to place an untimestamped utterance")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    tdir = Path(a.transcripts)
    files = sorted(p for p in tdir.iterdir() if p.suffix.lower() in {".cha", ".txt", ".pdf"}) if tdir.is_dir() else []
    if a.limit:
        files = files[:a.limit]
    if not files:
        sys.exit(f"No transcripts found in {tdir}")
    audio_dir = Path(a.audio)
    audio_files = sorted(p for p in audio_dir.iterdir() if p.suffix.lower() in config.AUDIO_EXTS) if audio_dir.is_dir() else []
    if not a.check and not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found. Install it (brew install ffmpeg), or run with --check.")

    problems, made = [], 0
    print(f"{'transcript':<26}{'audio':<26}{'utts':>5}{'timed':>6}{'est.':>5}{'start':>8}{'end':>8}{'speech s':>9}{'words':>6}{'wpm':>5}")
    for f in files:
        key = ts.base_name(f)
        p = plan(f, a)
        audio = find_audio(key, audio_files)
        segs = p["segments"]
        speech = sum(e - s for s, e in segs)
        wpm = round(p["words"] / (speech / 60)) if speech else 0
        note = ""
        if p["n_utts"] == 0:
            note = "no participant utterances in the Cinderella section"
        elif p["n_timed"] == 0:
            note = "NO TIMESTAMPS in this transcript (use the .cha file from AphasiaBank)"
        elif p["missing_words"] > max(3, 0.03 * p["words"]):
            note = (f"{p['n_missing']} utterance(s) ({p['missing_words']} words) have no timestamp and no usable "
                    f"neighbours: that audio will be missing")
        elif not 20 <= wpm <= 300:
            note = f"{wpm} words/min looks wrong: check audio match and timestamps"
        if audio is None:
            note = (note + "; " if note else "") + "no matching audio file"
        print(f"{f.name[:25]:<26}{(audio.name[:24] if audio else '-'):<26}{p['n_utts']:>5}{p['n_timed']:>6}{p['n_filled']:>5}"
              f"{(segs[0][0] if segs else 0):>8.1f}{(segs[-1][1] if segs else 0):>8.1f}{speech:>9.1f}{p['words']:>6}{wpm:>5}"
              + (f"   <-- {note}" if note else ""))
        if note:
            problems.append((f.name, note))
        if a.check or not segs or audio is None:
            continue
        out = Path(a.out) / f"{key}.wav"
        if out.exists() and not a.overwrite:
            continue
        cut(audio, segs, out, a.gap)
        made += 1

    if a.check:
        print("\nCheck only: no audio written." + ("" if not problems else f" {len(problems)} file(s) need attention (marked <--)."))
    else:
        print(f"\nWrote {made} trimmed recordings to {a.out}/" + (f"; {len(problems)} file(s) had problems (marked <--)." if problems else ""))


if __name__ == "__main__":
    main()
