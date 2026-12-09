#!/usr/bin/env python3
"""Stage 1: transcribe audio with Whisper.

    audio/<key>.wav  ->  whisper_out/<key>_whisper.txt

Default backend is LOCAL openai-whisper (audio never leaves your machine, which is
the safer choice for clinical recordings).  `--backend api` uses OpenAI's hosted
whisper-1 instead.

By default it reads audio_cinderella/ (made by trim_audio.py): the participant's Cinderella
retelling only, matching the participant-only human transcripts in cleaned/. Do NOT point it at
whole-session recordings: the extra speech inflates WER and makes transcription very slow.

    pip install openai-whisper        # local backend (also needs ffmpeg)
    python run_whisper.py --model-size small.en
"""
import argparse
import hashlib
import sys
from pathlib import Path

import config
from common import read_text  # noqa: F401  (kept for symmetry with other stages)


def transcribe_local(model_size):
    try:
        import whisper
    except ImportError:
        sys.exit("pip install openai-whisper   (and install ffmpeg), or use --backend api")
    model = whisper.load_model(model_size)

    def run(path):
        # temperature=0 + no previous-text conditioning keeps output reproducible and
        # reduces Whisper "looping" on disfluent speech.
        r = model.transcribe(str(path), language="en", temperature=0.0,
                             condition_on_previous_text=False, fp16=False)
        return r["text"].strip()
    return run


def transcribe_api():
    from common import get_client
    client = get_client()

    def run(path):
        with open(path, "rb") as f:
            r = client.audio.transcriptions.create(model="whisper-1", file=f,
                                                   language="en", temperature=0)
        return r.text.strip()
    return run

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", default=str(getattr(config, "AUDIO_CUT_DIR", config.ROOT / "audio_cinderella")),
                    help="folder of trimmed recordings (default: audio_cinderella/)")
    ap.add_argument("--out", default=str(config.HYP_DIR))
    ap.add_argument("--backend", choices=["local", "api"], default="local")
    ap.add_argument("--model-size", default=config.WHISPER_MODEL)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--seed", default="ds456",
                    help="files are processed in a fixed random order from this seed, so a partial run is a "
                         "random sample of all recordings (not just the first corpora alphabetically)")
    ap.add_argument("--no-shuffle", action="store_true", help="process files alphabetically instead")
    ap.add_argument("--part", help="split the work between computers, e.g. --part 1/2 on one Mac and "
                                   "--part 2/2 on the other (each file belongs to exactly one part)")
    a = ap.parse_args()

    files = sorted(p for p in Path(a.audio).iterdir() if p.suffix.lower() in config.AUDIO_EXTS) if Path(a.audio).is_dir() else []
    # Stable pseudo-random key per file NAME (same on every computer, whatever else is in the folder).
    def key(p):
        return int(hashlib.sha1(f"{a.seed}:{p.name}".encode()).hexdigest(), 16)
    if not a.no_shuffle:
        files = sorted(files, key=key)
    if a.part:
        k, n = (int(x) for x in a.part.split("/"))
        if not 1 <= k <= n:
            sys.exit("--part must look like 1/2 or 2/2")
        files = [p for p in files if key(p) % n == k - 1]
        print(f"Part {k} of {n}: {len(files)} audio files belong to this part.")
    if a.limit:
        files = files[:a.limit]
    if not files:
        sys.exit(f"No audio files found in {a.audio}. Run  python trim_audio.py --check  then  python trim_audio.py  "
                 f"to cut the recordings down to the Cinderella retelling first.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    todo = [p for p in files if a.overwrite or not (out / f"{p.stem}_whisper.txt").exists()]
    print(f"{len(files)} audio files, {len(todo)} to transcribe (backend={a.backend}).")
    if not todo:
        return
    run = transcribe_local(a.model_size) if a.backend == "local" else transcribe_api()
    for n, p in enumerate(todo, 1):
        print(f"[{n}/{len(todo)}] {p.name}")
        (out / f"{p.stem}_whisper.txt").write_text(run(p) + "\n", encoding="utf-8")
    print(f"Saved Whisper transcripts to {out}")


if __name__ == "__main__":
    main()
