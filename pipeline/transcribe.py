"""Transcribe the trimmed recordings with Whisper, locally.

    data/audio_cinderella/<key>.wav  ->  data/whisper_out/<key>_whisper.txt

Whisper runs on your own computer, so the audio never leaves it. This is the slow
step (we used base.en and the full set took over a day on a laptop). Files that are
already transcribed are skipped, so it's fine to stop and restart.

    python transcribe.py                    # everything not done yet
    python transcribe.py --limit 5          # try a few first
    python transcribe.py --model-size small.en
"""

import argparse
import sys
from pathlib import Path

import config


def load_whisper(model_size):
    try:
        import whisper
    except ImportError:
        sys.exit("openai-whisper is missing: pip install -r requirements.txt (and install ffmpeg)")
    model = whisper.load_model(model_size)

    def transcribe(path):
        # temperature 0 and no conditioning on earlier text make the output repeatable and
        # stop Whisper from getting stuck repeating itself on disfluent speech
        result = model.transcribe(str(path), language="en", temperature=0.0,
                                  condition_on_previous_text=False, fp16=False)
        return result["text"].strip()
    return transcribe


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", default=str(config.AUDIO_CUT_DIR), help="trimmed recordings")
    ap.add_argument("--out", default=str(config.HYP_DIR))
    ap.add_argument("--model-size", default=config.WHISPER_MODEL)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    audio_dir, out = Path(a.audio), Path(a.out)
    files = sorted(p for p in audio_dir.iterdir() if p.suffix.lower() in config.AUDIO_EXTS) if audio_dir.is_dir() else []
    if not files:
        sys.exit(f"No audio in {audio_dir}. Run trim_audio.py first.")
    todo = [p for p in files if a.overwrite or not (out / f"{p.stem}_whisper.txt").exists()]
    todo = todo[:a.limit] if a.limit else todo
    print(f"{len(files)} recordings, {len(todo)} to transcribe")
    if not todo:
        return

    out.mkdir(parents=True, exist_ok=True)
    transcribe = load_whisper(a.model_size)
    for n, p in enumerate(todo, 1):
        print(f"[{n}/{len(todo)}] {p.name}", flush=True)
        (out / f"{p.stem}_whisper.txt").write_text(transcribe(p) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
