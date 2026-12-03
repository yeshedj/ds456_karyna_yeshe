"""Shared helpers: file pairing, CSV I/O, text normalization, word alignment, OpenAI calls."""
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import Other.config as config

# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------


def key_of(path):
    """'adler22a_cinderella.txt' / 'adler22a_whisper.txt' -> 'adler22a'."""
    return re.sub(r"_(cinderella|whisper).*$", "", Path(path).stem)


def index_dir(folder, pattern="*.txt"):
    return {key_of(p): p for p in sorted(Path(folder).glob(pattern))}


def load_pairs(ref_dir, hyp_dir, limit=None, verbose=True):
    """Return {key: (ref_path, hyp_path)} for recordings that have BOTH transcripts."""
    refs, hyps = index_dir(ref_dir), index_dir(hyp_dir)
    keys = sorted(set(refs) & set(hyps))
    if verbose:
        for k in sorted(set(refs) - set(hyps)):
            print(f"  note: {k} has a human transcript but no Whisper transcript (skipped)")
        for k in sorted(set(hyps) - set(refs)):
            print(f"  note: {k} has a Whisper transcript but no human transcript (skipped)")
    if limit:
        keys = keys[:limit]
    return {k: (refs[k], hyps[k]) for k in keys}


def read_text(path):
    return Path(path).read_text(encoding="utf-8").strip()


def read_csv(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_groups():
    return {r["file"]: r["group"] for r in read_csv(config.GROUPS_CSV)}


def numbered(text, sentences=False):
    """Prefix each line with a 1-based number so the model can cite line locations."""
    if sentences:
        lines = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    else:
        lines = [l for l in text.splitlines() if l.strip()]
    return "\n".join(f"{i}: {l}" for i, l in enumerate(lines, 1))


# --------------------------------------------------------------------------
# Text normalization (used by every metric, so changes here apply everywhere)
# --------------------------------------------------------------------------

FILLERS = {"um", "uh", "er", "erm", "hmm", "mm", "mhm", "uhm", "ah", "eh"}
_CHAT_JUNK = re.compile(r"&[-+=~]?\w+|\[[^\]]*\]|<|>|\(\.+\)|\bxxx\b|\+[/.]+|@\w+")


def normalize(text, level="lenient"):
    """Return a list of word tokens.

    strict  : lowercase, remove punctuation (keeps hyphenated words as one token).
    lenient : strict, plus the differences that are usually NOT real transcription
              errors: hyphen/space variants ("step-sister" = "step sister"),
              filler words (um, uh ...), CHAT markup, and immediate repetitions
              ("the the" -> "the").
    """
    t = text.lower().replace("\u2019", "'")
    if level == "lenient":
        t = _CHAT_JUNK.sub(" ", t)
        t = t.replace("-", " ")
    t = re.sub(r"[^a-z0-9'\- ]+", " ", t)
    toks = [w.strip("'-") for w in t.split()]
    toks = [w for w in toks if w]
    if level == "lenient":
        toks = [w for w in toks if w not in FILLERS]
        out = []
        for w in toks:
            if not out or out[-1] != w:
                out.append(w)
        toks = out
    return toks


# --------------------------------------------------------------------------
# Edit distance / LCS (pure Python, no dependencies)
# --------------------------------------------------------------------------


def align(ref, hyp):
    """Levenshtein alignment. Returns (distance, ops); ops = [(op, ref_tok, hyp_tok)]
    with op in {'=', 'S', 'D', 'I'}."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("I", "", hyp[j - 1]))
            j -= 1
    return d[n][m], ops[::-1]


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def f1(p, r):
    return 2 * p * r / (p + r) if (p + r) else 0.0


def lcs_scores(ref, hyp):
    """LCS-based precision / recall / F1 (this is also ROUGE-L)."""
    l = lcs_len(ref, hyp)
    p = l / len(hyp) if hyp else 0.0
    r = l / len(ref) if ref else 0.0
    return p, r, f1(p, r)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def cohen_kappa(x, y):
    """Cohen's kappa for two equal-length label lists."""
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(x, y)) / n
    labels = set(x) | set(y)
    pe = sum((x.count(l) / n) * (y.count(l) / n) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


# --------------------------------------------------------------------------
# OpenAI helpers (lazy import so the non-GPT stages run without the library)
# --------------------------------------------------------------------------


def get_client():
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("Install the OpenAI library first:  pip install openai")
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit('Set your API key first:  export OPENAI_API_KEY="sk-..."')
    return OpenAI()


def ask(client, model, instructions, text, temperature=None, retries=3):
    """One Responses-API call. store=False keeps the response off OpenAI's servers."""
    kwargs = dict(model=model, instructions=instructions, input=text, store=False)
    if temperature is not None:
        kwargs["temperature"] = temperature
    try:
        import openai
        retryable = (openai.RateLimitError, openai.APIConnectionError,
                     openai.APITimeoutError, openai.InternalServerError)
    except ImportError:
        retryable = ()
    for attempt in range(retries):
        try:
            return client.responses.create(**kwargs).output_text.strip()
        except retryable as e:
            if attempt == retries - 1:
                raise
            wait = 2 ** (attempt + 1)
            print(f"  {type(e).__name__}; retrying in {wait}s ...")
            time.sleep(wait)


def parse_json(text):
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object found")
    return json.loads(t[start:end + 1])


def ask_json(client, model, instructions, text, temperature=None):
    raw = ""
    for _ in range(3):
        raw = ask(client, model, instructions, text, temperature)
        try:
            return parse_json(raw)
        except ValueError:
            instructions += "\nReturn ONLY valid JSON, with no other text."
    raise RuntimeError("Model did not return valid JSON. Last reply began: " + raw[:200])


def add_gpt_args(p):
    p.add_argument("--model", default=config.GPT_MODEL, help=f"default: {config.GPT_MODEL}")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--ref", default=str(config.REF_DIR))
    p.add_argument("--hyp", default=str(config.HYP_DIR))
    p.add_argument("--gpt-dir", default=str(config.GPT_DIR))
    p.add_argument("--limit", type=int)
    p.add_argument("--dry-run", action="store_true", help="print the first prompt, send nothing")
    p.add_argument("--overwrite", action="store_true", help="redo items already in the output CSV")


PRIVACY_NOTE = ("PRIVACY: transcripts are sent to OpenAI's API (store=False, but abuse-monitoring "
                "logs may persist unless you have Zero Data Retention). Confirm your AphasiaBank/"
                "TalkBank data-use terms and ethics approval allow this. Use --dry-run first.")
