"""Build the frozen annotation text for every submission and group exact duplicates.

Usage: python3 freeze_text.py COMMENTS.jsonl ATTACHMENT_TEXT.jsonl OCR_CORRECTIONS.jsonl OUT.jsonl

Frozen text is the comment body followed by its attachment texts in attachment order. OCR files use
the person-corrected text, and an attachment that repeats the body is left out. Submissions with
identical frozen text share one row, with every submission ID and the count.
"""
import difflib
import json
import re
import sys
from collections import defaultdict

from select_for_labeling import clean

ZERO_WIDTH = re.compile("[​‌‍⁠﻿]")
REPEAT_RATIO = 0.9     # word-level similarity above which an attachment counts as a copy of the body
MISSING_ATTACHMENT = {"ATF-2026-0266-3365"}  # the export lists an attachment for it but no file exists


def normalize(text):
    """Drop zero-width characters and collapse whitespace."""
    return re.sub(r"\s+", " ", ZERO_WIDTH.sub("", text)).strip()


def fix_ligatures(text):
    """PDF text layers store the ff ligature as #; restore it inside words but not in URLs."""
    return " ".join(tok if "/" in tok else re.sub(r"(?<=[A-Za-z])#(?=[A-Za-z])", "ff", tok) for tok in text.split())


def repeats_body(attachment, body):
    """True when an attachment's text is a copy of the comment body."""
    return difflib.SequenceMatcher(None, attachment.split(), body.split(), autojunk=False).ratio() >= REPEAT_RATIO


def group_exact(texts):
    """Group {id: text} by identical text. Returns [(group_id, text, ids)] largest group first."""
    by_text = defaultdict(list)
    for cid, text in texts.items():
        by_text[text].append(cid)
    ordered = sorted(by_text.items(), key=lambda item: (-len(item[1]), min(item[1])))
    return [(f"exact_{n:03d}", text, sorted(ids)) for n, (text, ids) in enumerate(ordered, 1)]


def main():
    """Build the frozen text for every submission and write one row per group of identical texts."""
    comments_path, attachments_path, corrections_path, out_path = sys.argv[1:5]
    with open(corrections_path, encoding="utf-8") as fh:
        corrected = {rec["file"]: rec["text"] for rec in map(json.loads, fh)}
    with open(attachments_path, encoding="utf-8") as fh:
        attachments = {row["comment_id"]: row["attachments"] for row in map(json.loads, fh)}
    texts, parts = {}, {}
    with open(comments_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            body = normalize(clean(rec.get("comment")))
            pieces, used, dropped = [body], [], []
            for att in attachments.get(rec["id"], []):
                if att["method"] == "ocr":
                    if att["file"] not in corrected:
                        sys.exit(f"{att['file']} was read by OCR and has not been reviewed")
                    text = corrected[att["file"]]
                else:
                    text = fix_ligatures(att["text"])
                text = normalize(text)
                if repeats_body(text, body):
                    dropped.append(att["file"])
                else:
                    pieces.append(text)
                    used.append(att["file"])
            texts[rec["id"]] = normalize(" ".join(pieces))
            parts[rec["id"]] = {"attachments_used": used, "attachments_dropped": dropped}
    groups = group_exact(texts)
    with open(out_path, "w", encoding="utf-8") as fh:
        for group_id, text, ids in groups:
            problem = ("blank text" if not text else
                       "attachment listed in the export but not retrieved" if MISSING_ATTACHMENT & set(ids) else "")
            fh.write(json.dumps({"group_id": group_id, "submission_count": len(ids), "submission_ids": ids,
                                 "words": len(text.split()), "record_status": "quarantined" if problem else "ready",
                                 "source_problem": problem, **parts[ids[0]], "text": text}) + "\n")
    quarantined = [g for g in groups if not g[1] or MISSING_ATTACHMENT & set(g[2])]
    print(f"{len(texts)} submissions, {len(groups)} distinct frozen texts, "
          f"{sum(len(g[2]) > 1 for g in groups)} shared by 2+ submissions, "
          f"largest {len(groups[0][2])}, quarantined {len(quarantined)}")


if __name__ == "__main__":
    main()
