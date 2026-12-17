"""Clean AphasiaBank CHAT transcripts down to the participant's Cinderella retelling.

Keeps only the participant's (*PAR) lines inside the Cinderella gem (@G: Cinderella),
strips the CHAT codes, and writes plain text to data/cleaned/<key>_cinderella.txt.
This is the "human transcript" that Whisper's output is compared against.

    python clean_transcripts.py data/transcripts -o data/cleaned
    python clean_transcripts.py data/transcripts --list-gems    # see which sections exist
"""

import argparse
import logging
import re
import sys
from pathlib import Path

GEM_PATTERN = r"cinder"       # gem names that count as the Cinderella section
EXCLUDE_PATTERN = r"intro"    # ...except the introduction to the task

# CHAT spells some casual speech as one word; expand them so they match Whisper's spelling
EXPANSIONS = {
    "hasta": "has to", "hadta": "had to", "hafta": "have to", "needta": "need to",
    "oughta": "ought to", "supposta": "supposed to", "usta": "used to", "sorta": "sort of",
    "kinda": "kind of", "lotta": "lot of", "coulda": "could have", "woulda": "would have",
    "shoulda": "should have", "dunno": "don't know", "lemme": "let me", "gimme": "give me",
}


def gem_matches(gem, include=GEM_PATTERN, exclude=EXCLUDE_PATTERN):
    if not gem:
        return False
    if exclude and re.search(exclude, gem, re.I):
        return False
    return bool(re.search(include, gem, re.I))


def load_text(path):
    """Read a .cha, .txt or .pdf transcript as one string."""
    if path.suffix.lower() == ".pdf":
        logging.getLogger("pdfminer").setLevel(logging.ERROR)
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        text = re.sub(r"(?im)^\s*(?:page\s+)?\d+(?:\s*(?:of|/)\s*\d+)?\s*$", "", text)   # page numbers
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    # PDF exports from TalkBank have links and print dates in the header/footer
    text = re.sub(r"(?i)\S*(?:https?://|talkbank\.org)\S*(?:[ \t]+\d{1,2}/\d{1,2}\b)?", "", text)
    return re.sub(r"(?i)\b\d{1,2}/\d{1,2}/\d{2,4},?[ \t]+\d{1,2}:\d{2}[ \t]*[AP]M", "", text)


def base_name(path):
    """'elman04a-transcript.pdf' -> 'elman04a'."""
    return re.sub(r"[-_ ]?transcripts?$", "", path.stem, flags=re.I)


def parse_chat(text):
    """Split a CHAT transcript into utterances: {speaker, gem, text, mor}.

    Lines that don't start with *, % or @ continue the line above. In PDF exports the
    %mor tier wraps too, so continuation lines go to whichever tier they belong to
    (otherwise codes like "det|the" would end up in the spoken text).
    """
    text = re.sub(r"(?<=\S)(?=(?:\*[A-Za-z0-9]{3}:|@G:|@Bg:|@Eg:))", "\n", text)   # split merged lines

    utterances, gem, utt, tier = [], None, None, None
    for line in (l.strip() for l in text.splitlines()):
        if not line:
            continue
        if line.startswith(("@G:", "@Bg:")):
            gem = line.split(":", 1)[1].strip()
            utt = tier = None
        elif line.startswith("@Eg:"):
            gem = utt = tier = None
        elif line.startswith("@End"):
            break
        elif line.startswith("*"):
            speaker, _, body = line[1:].partition(":")
            utt = {"speaker": speaker.strip(), "gem": gem, "text": body.strip(), "mor": ""}
            tier = None
            utterances.append(utt)
        elif line.startswith("%"):
            tier = line[1:].split(":", 1)[0].strip().lower()
            if tier == "mor" and utt:
                utt["mor"] = line.split(":", 1)[1].strip()
        elif not line.startswith("@") and utt:
            if tier is None:
                utt["text"] += " " + line
            elif tier == "mor":
                utt["mor"] += " " + line
    return utterances


def clean_utterance(text, keep_retracing=True):
    """Turn one CHAT utterance into plain text."""
    t = text.replace("â€“", "-").replace("â€™", "'")                   # encoding leftovers
    t = re.sub(r"\s*[^\w\s.,?!\x27\x22-]{0,2}\d+_\d+[^\w\s.,?!\x27\x22-]{0,2}", " ", t)   # media timestamps
    t = re.sub(r"(?i)\S*(?:https?|talkbank)\S*", " ", t)
    t = re.sub(r"\S+\s+\[::?\s*([^\]]+?)\s*\]", r"\1", t)             # "word [: target]" -> target word
    if not keep_retracing:
        t = re.sub(r"(<[^<>]*>|\S+)\s*\[//?\]", " ", t)               # drop retraced words
    t = re.sub(r"\+(?:\.\.\.|//?\.|/\?|\.\.\?)", "...", t)            # trailing off / interruptions
    t = re.sub(r"\[[^\]]*\]|&[=+\-~]\S*|\(\.+\)|\b(?:xxx|yyy|www)\b", " ", t)   # codes, gestures, pauses
    t = re.sub(r"[<>]", " ", t)
    t = re.sub(r"\bo@l\b", "oh", t, flags=re.I)                        # letters said aloud
    t = re.sub(r"\b(\w)@l\b", lambda m: m.group(1).upper(), t)
    t = re.sub(r"@[\w:]+|\(\w+\)|:", "", t)                            # other @ codes, omitted sounds, lengthening
    for short, full in EXPANSIONS.items():
        t = re.sub(rf"\b{short}\b", full, t, flags=re.I)

    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([,.?!])", r"\1", t)
    t = re.sub(r"^[,.\s]+", "", t)
    if not re.search(r"[A-Za-z0-9]", t):
        return ""
    return t if t.endswith((".", "?", "!")) else t + "."


def proper_nouns(utterances):
    """Names marked as proper nouns (propn) on the %mor tier, so we can capitalize them."""
    names = set()
    for u in utterances:
        for lemma in re.findall(r"propn\|([^\s~|]+)", u["mor"]):
            name = re.sub(r"-.*$", "", lemma)
            if name.isalpha():
                names.add(name.lower())
    return names


def apply_casing(text, names):
    text = re.sub(r"\bi\b", "I", text)
    for name in names:
        text = re.sub(rf"\b{re.escape(name)}\b", name.capitalize(), text, flags=re.I)
    return re.sub(r"(^|(?<!\.)[.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)


def process_transcript(text, include=GEM_PATTERN, exclude=EXCLUDE_PATTERN, speaker="PAR",
                       keep_retracing=True, one_per_line=False):
    """Full cleaning for one transcript; returns the retelling as plain text."""
    utts = [u for u in parse_chat(text) if u["speaker"] == speaker and gem_matches(u["gem"], include, exclude)]
    names = proper_nouns(utts)
    lines = [apply_casing(c, names) for c in (clean_utterance(u["text"], keep_retracing) for u in utts) if c]
    return ("\n" if one_per_line else " ").join(lines).strip()


def pick_one_per_recording(files):
    """If a recording has more than one transcript file, prefer .cha (it has the timestamps
    trim_audio.py needs), then .txt, then .pdf."""
    rank = {".cha": 0, ".txt": 1, ".pdf": 2}
    best = {}
    for f in files:
        k = base_name(f).lower()
        if k not in best or rank.get(f.suffix.lower(), 9) < rank.get(best[k].suffix.lower(), 9):
            best[k] = f
    return sorted(best.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="transcript files or folders (.cha, .txt, .pdf)")
    ap.add_argument("-o", "--outdir", help="output folder (default: next to each input)")
    ap.add_argument("--gem-pattern", default=GEM_PATTERN)
    ap.add_argument("--exclude-pattern", default=EXCLUDE_PATTERN)
    ap.add_argument("--speaker", default="PAR")
    ap.add_argument("--drop-retracing", action="store_true", help="remove self-corrections marked [/] and [//]")
    ap.add_argument("--one-per-line", action="store_true", help="write one utterance per line")
    ap.add_argument("--list-gems", action="store_true", help="print the gem sections in each file and exit")
    ap.add_argument("--skip-existing", action="store_true", help="don't redo files that are already cleaned")
    a = ap.parse_args()

    files = []
    for p in map(Path, a.inputs):
        if p.is_dir():
            files += [f for f in p.iterdir() if f.suffix.lower() in {".cha", ".txt", ".pdf"}]
        else:
            files.append(p)
    files = pick_one_per_recording(files)
    if any(f.suffix.lower() == ".pdf" for f in files):
        try:
            import pdfplumber  # noqa: F401
        except ImportError:
            sys.exit("Reading PDF transcripts needs pdfplumber: pip install pdfplumber")

    if a.list_gems:
        for f in files:
            counts = {}
            for u in parse_chat(load_text(f)):
                if u["speaker"] == a.speaker:
                    counts[u["gem"] or "(no gem)"] = counts.get(u["gem"] or "(no gem)", 0) + 1
            print(f"\n{f.name}")
            for gem, n in counts.items():
                mark = "  <- used" if gem_matches(gem, a.gem_pattern, a.exclude_pattern) else ""
                print(f"    {gem}: {n}{mark}")
        return

    saved = skipped = 0
    for f in files:
        outdir = Path(a.outdir) if a.outdir else f.parent
        out = outdir / f"{base_name(f)}_cinderella.txt"
        if a.skip_existing and out.exists():
            skipped += 1
            continue
        text = process_transcript(load_text(f), a.gem_pattern, a.exclude_pattern, a.speaker,
                                  not a.drop_retracing, a.one_per_line)
        if not text:
            print(f"{f.name}: no Cinderella speech found, skipped")
            continue
        outdir.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        saved += 1
    print(f"Cleaned {saved} transcript(s)" + (f", {skipped} were already done" if skipped else ""))


if __name__ == "__main__":
    main()
