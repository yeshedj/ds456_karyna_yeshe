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

def transcribe_mlx(model_size):
    try:
        import mlx_whisper
    except ImportError:
        sys.exit("pip install mlx-whisper   (Apple Silicon only), or use --backend local")
    repo = f"mlx-community/whisper-{model_size}-mlx"

    def run(path):
        # Same decoding settings as the local backend, so results are comparable.
        r = mlx_whisper.transcribe(str(path), path_or_hf_repo=repo, language="en",
                                   temperature=0.0, condition_on_previous_text=False)
        return r["text"].strip()
    return run

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", default=str(getattr(config, "AUDIO_CUT_DIR", config.ROOT / "audio_cinderella")),
                    help="folder of trimmed recordings (default: audio_cinderella/)")
    ap.add_argument("--out", default=str(config.HYP_DIR))
    ap.add_argument("--backend", choices=["local", "api", "mlx"], default="mlx")
    ap.add_argument("--model-size", default=config.WHISPER_MODEL)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    files = sorted(p for p in Path(a.audio).iterdir() if p.suffix.lower() in config.AUDIO_EXTS) if Path(a.audio).is_dir() else []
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
    if a.backend == "local":
        run = transcribe_local(a.model_size)
    elif a.backend == "mlx":
        run = transcribe_mlx(a.model_size)
    else:
        run = transcribe_api()
    for n, p in enumerate(todo, 1):
        print(f"[{n}/{len(todo)}] {p.name}")
        (out / f"{p.stem}_whisper.txt").write_text(run(p) + "\n", encoding="utf-8")
    print(f"Saved Whisper transcripts to {out}")


if __name__ == "__main__":
    main()
