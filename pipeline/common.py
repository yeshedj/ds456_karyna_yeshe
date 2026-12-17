# Helper functions used by more than one pipeline script:
# finding transcript pairs, reading/writing CSVs, text normalization,
# alignment metrics, and calling the OpenAI API.

import csv
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from rapidfuzz.distance import Levenshtein

import config


# ---- files -----------------------------------------------------------------

def key_of(path):
    """Recording id from a file name, e.g. 'adler22a_whisper.txt' -> 'adler22a'."""
    return re.sub(r"_(cinderella|whisper).*$", "", Path(path).stem)


def index_dir(folder, pattern="*.txt"):
    """{recording id: path} for every matching file in a folder."""
    return {key_of(p): p for p in sorted(Path(folder).glob(pattern))}


def load_pairs(ref_dir, hyp_dir, limit=None):
    """{id: (human transcript path, Whisper transcript path)} for recordings that have both."""
    refs, hyps = index_dir(ref_dir), index_dir(hyp_dir)
    keys = sorted(set(refs) & set(hyps))
    missing = len(set(refs) ^ set(hyps))
    if missing:
        print(f"  {missing} recording(s) only have one of the two transcripts and are skipped")
    if limit:
        keys = keys[:limit]
    return {k: (refs[k], hyps[k]) for k in keys}


def read_text(path):
    return Path(path).read_text(encoding="utf-8").strip()


def read_csv(path):
    """List of dicts, or [] if the file doesn't exist yet."""
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def numbered(text, sentences=False):
    """Number each line (or sentence) so GPT can point to where it found something."""
    if sentences:
        lines = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    else:
        lines = [l for l in text.splitlines() if l.strip()]
    return "\n".join(f"{i}: {l}" for i, l in enumerate(lines, 1))


# ---- text normalization ------------------------------------------------------

FILLERS = {"um", "uh", "er", "erm", "hmm", "mm", "mhm", "uhm", "ah", "eh"}
CHAT_CODES = re.compile(r"&[-+=~]?\w+|\[[^\]]*\]|<|>|\(\.+\)|\bxxx\b|\+[/.]+|@\w+")


def normalize(text, level="lenient"):
    """Split text into lowercase word tokens without punctuation.

    "strict" only lowercases and strips punctuation. "lenient" also removes things that
    aren't real transcription errors: fillers (um, uh), leftover CHAT codes, hyphen vs.
    space ("step-sister" vs "step sister"), and immediate repeats ("the the" -> "the").
    """
    t = text.lower().replace("\u2019", "'")
    if level == "lenient":
        t = CHAT_CODES.sub(" ", t).replace("-", " ")
    t = re.sub(r"[^a-z0-9'\- ]+", " ", t)
    words = [w.strip("'-") for w in t.split()]
    words = [w for w in words if w]
    if level == "lenient":
        words = [w for w in words if w not in FILLERS]
        words = [w for i, w in enumerate(words) if i == 0 or words[i - 1] != w]
    return words


# ---- alignment metrics -------------------------------------------------------

def align(ref, hyp):
    """Word-level edit alignment between two token lists.

    Returns (edit distance, ops) where each op is (code, ref word, hyp word) and
    code is '=' (match), 'S' (substitution), 'D' (deletion) or 'I' (insertion).
    """
    ref, hyp = list(ref), list(hyp)
    ops, i, j = [], 0, 0
    for e in Levenshtein.editops(ref, hyp):
        while i < e.src_pos and j < e.dest_pos:      # matching words before this edit
            ops.append(("=", ref[i], hyp[j]))
            i, j = i + 1, j + 1
        if e.tag == "replace":
            ops.append(("S", ref[i], hyp[j]))
            i, j = i + 1, j + 1
        elif e.tag == "delete":
            ops.append(("D", ref[i], ""))
            i += 1
        else:
            ops.append(("I", "", hyp[j]))
            j += 1
    while i < len(ref) and j < len(hyp):
        ops.append(("=", ref[i], hyp[j]))
        i, j = i + 1, j + 1
    return sum(o != "=" for o, _, _ in ops), ops


def lcs_len(a, b):
    """Length of the longest common subsequence of two token lists."""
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
    """LCS precision, recall and F1 (the same thing as ROUGE-L)."""
    n = lcs_len(ref, hyp)
    p = n / len(hyp) if hyp else 0.0
    r = n / len(ref) if ref else 0.0
    return p, r, f1(p, r)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


# ---- OpenAI ------------------------------------------------------------------

PRIVACY_NOTE = ("Note: transcripts are sent to the OpenAI API (store=False). Make sure this is allowed "
                "under your AphasiaBank data-use agreement.")


def get_client():
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("The openai package is missing: pip install -r requirements.txt")
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. See the README for how to get and set a key.")
    return OpenAI()


def ask(client, model, instructions, text, temperature=None, retries=6):
    """Send one request and return the reply text. Retries with backoff on rate limits
    and connection errors. store=False means OpenAI doesn't keep the response."""
    import openai
    retryable = (openai.RateLimitError, openai.APIConnectionError,
                 openai.APITimeoutError, openai.InternalServerError)
    kwargs = dict(model=model, instructions=instructions, input=text, store=False)
    if temperature is not None:
        kwargs["temperature"] = temperature
    for attempt in range(retries):
        try:
            return client.responses.create(**kwargs).output_text.strip()
        except retryable as e:
            if attempt == retries - 1:
                raise
            wait = min(60, 2 ** (attempt + 1)) + random.random() * 2
            print(f"  {type(e).__name__}, retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)


def parse_json(text):
    """Pull the JSON object out of a reply (GPT sometimes wraps it in ``` fences)."""
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object found")
    return json.loads(t[start:end + 1])


def ask_json(client, model, instructions, text, temperature=None):
    """Like ask(), but parses the reply as JSON. Tries up to 3 times."""
    raw = ""
    for _ in range(3):
        raw = ask(client, model, instructions, text, temperature)
        try:
            return parse_json(raw)
        except ValueError:
            instructions += "\nReturn ONLY valid JSON, with no other text."
    raise RuntimeError("Model did not return valid JSON. Reply started with: " + raw[:200])


def add_gpt_args(parser):
    """Command-line options shared by all of the GPT scripts."""
    parser.add_argument("--model", default=config.GPT_MODEL)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--ref", default=str(config.REF_DIR), help="cleaned human transcripts")
    parser.add_argument("--hyp", default=str(config.HYP_DIR), help="Whisper transcripts")
    parser.add_argument("--gpt-dir", default=str(config.GPT_DIR))
    parser.add_argument("--limit", type=int, help="only use the first N recordings")
    parser.add_argument("--dry-run", action="store_true", help="print the first prompt and send nothing")
    parser.add_argument("--overwrite", action="store_true", help="redo items that are already done")
    parser.add_argument("--workers", type=int, default=8, help="requests sent at the same time")


def run_parallel(todo, work, handle, save, label, workers=8, save_every=10):
    """Run work(item) on every item using several threads (API calls mostly wait on the
    network, so this is a lot faster than one at a time).

    handle(item, result) is called on the main thread as each result comes back, and
    save() writes progress to disk every `save_every` results and at the end. If an item
    fails it is skipped, so re-running the script picks it up again. Ctrl+C saves first.
    """
    if not todo:
        return
    print(f"{len(todo)} {label} requests, {workers} at a time", flush=True)
    done = failed = unsaved = 0
    ex = ThreadPoolExecutor(max_workers=max(1, workers))
    futures = {ex.submit(work, item): item for item in todo}
    try:
        for fut in as_completed(futures):
            item = futures[fut]
            done += 1
            try:
                result = fut.result()
            except Exception as e:
                failed += 1
                print(f"[{done}/{len(todo)}] failed {item[0]}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                continue
            handle(item, result)
            print(f"[{done}/{len(todo)}] {item[0]}", flush=True)
            unsaved += 1
            if unsaved >= save_every:
                save()
                unsaved = 0
    except KeyboardInterrupt:
        print("\nStopped. Saving finished results; run again to continue.", flush=True)
        ex.shutdown(wait=False, cancel_futures=True)
        save()
        raise SystemExit(130)
    ex.shutdown(wait=True)
    save()
    if failed:
        print(f"{failed} item(s) failed. Run the script again to retry them.")
