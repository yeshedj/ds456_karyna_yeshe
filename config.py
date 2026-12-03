"""Single place for paths and defaults. Edit here, not in the individual scripts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

TRANSCRIPTS_DIR = ROOT / "transcripts"   # raw AphasiaBank transcripts (.cha / .txt / .pdf)
AUDIO_DIR = ROOT / "audio"          # FULL-session recordings: <key>.wav / .mp3 / .m4a ...
AUDIO_CUT_DIR = ROOT / "audio_cinderella"   # trimmed to the Cinderella retelling by trim_audio.py
REF_DIR = ROOT / "cleaned"          # human transcripts:     <key>_cinderella.txt (participant lines only)
HYP_DIR = ROOT / "whisper_out"      # Whisper transcripts:   <key>_whisper.txt
GPT_DIR = ROOT / "gpt"              # all GPT outputs (summaries, rubric codes, Q&A)
EVAL_DIR = ROOT / "evaluation"      # transcript metrics + final report

# Optional: groups.csv with columns  file,group  (e.g. stroke_control / non_stroke_control)
GROUPS_CSV = ROOT / "groups.csv"

# Model names. Override with environment variables; nothing is hard-wired in the scripts.
GPT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-6-luna")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small.en")   # local openai-whisper size

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".mp4", ".webm"}
