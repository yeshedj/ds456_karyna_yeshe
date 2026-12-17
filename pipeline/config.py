# Paths and default settings shared by every pipeline script.
# If you move a folder or want a different model, change it here.

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Inputs (from AphasiaBank)
DATA_DIR = ROOT / "data"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"         # raw CHAT transcripts (.cha, or .pdf/.txt exports)
AUDIO_DIR = DATA_DIR / "audio"                     # full-session recordings

# Made by the pipeline
AUDIO_CUT_DIR = DATA_DIR / "audio_cinderella"      # audio trimmed to the Cinderella retelling
REF_DIR = DATA_DIR / "cleaned"                     # cleaned human transcripts: <key>_cinderella.txt
HYP_DIR = DATA_DIR / "whisper_out"                 # Whisper transcripts:       <key>_whisper.txt
OUTPUT_DIR = ROOT / "output"
EVAL_DIR = OUTPUT_DIR / "evaluation"               # transcript metrics + REPORT.md
GPT_DIR = OUTPUT_DIR / "gpt"                       # everything that comes from GPT

# Models (can be overridden with environment variables)
GPT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-6-luna")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base.en")

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".mp4", ".webm"}
