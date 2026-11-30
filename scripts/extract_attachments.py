"""Extract attachment text into one JSONL row per comment.

Usage: python3 -I extract_attachments.py ATTACHMENTS.zip OUT.jsonl

Per attachment a Word file is preferred over a PDF, and a PDF with no text layer (under MIN_WORDS
words) or an image is read with tesseract. Needs pdftotext, pdftoppm and tesseract on the PATH.
Rows with "ocr": true must be checked by a person against the original image.
"""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict

MIN_WORDS = 50         # a PDF below this has no usable text layer
PRIORITY = {"docx": 0, "pdf": 1, "png": 2, "jpg": 2}
NAME = re.compile(r"(ATF-2026-0266-\d+)_attachment_(\d+)\.(docx|pdf|png|jpg)$")
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def squash(text):
    """Collapse whitespace the same way as comment bodies."""
    return re.sub(r"\s+", " ", text).strip()


def docx_text(path):
    """Paragraph and table-cell text of a Word file, in document order."""
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    return " ".join("".join(t.text or "" for t in p.iter(W + "t")) for p in root.iter(W + "p"))


def run(*cmd):
    """Run a command and return its output, raising an error if it fails."""
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def ocr_image(path):
    """The text of an image, read with tesseract."""
    return run("tesseract", path, "-", "-l", "eng")


def ocr_pdf(path, workdir):
    """Render each page at 300 dpi and OCR it."""
    run("pdftoppm", "-r", "300", "-png", path, os.path.join(workdir, "page"))
    return " ".join(ocr_image(png) for png in sorted(glob.glob(os.path.join(workdir, "page*.png"))))


def pick(paths):
    """Order the formats of one attachment by preference."""
    return sorted(paths, key=lambda p: PRIORITY[p.rsplit(".", 1)[1]])


def read_attachment(paths):
    """Return (text, method, file) for one attachment given all its formats."""
    ordered = pick(paths)
    for path in ordered:
        ext = path.rsplit(".", 1)[1]
        if ext == "docx":
            return squash(docx_text(path)), "docx", path
        if ext == "pdf":
            text = squash(run("pdftotext", "-q", path, "-"))
            if len(text.split()) >= MIN_WORDS:
                return text, "pdftotext", path
    images = [p for p in ordered if p.rsplit(".", 1)[1] in ("png", "jpg")]
    if images:
        return squash(ocr_image(images[0])), "ocr", images[0]
    with tempfile.TemporaryDirectory() as tmp:
        return squash(ocr_pdf(ordered[0], tmp)), "ocr", ordered[0]


def main():
    """Extract the text of every attachment in a zip into one JSONL row per comment."""
    zip_path, out_path = sys.argv[1], sys.argv[2]
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        groups = defaultdict(lambda: defaultdict(list))
        for path in sorted(glob.glob(os.path.join(tmp, "files", "*"))):
            comment_id, index, _ = NAME.search(os.path.basename(path)).groups()
            groups[comment_id][int(index)].append(path)
        rows = []
        for comment_id in sorted(groups):
            parts = []
            for index in sorted(groups[comment_id]):
                text, method, path = read_attachment(groups[comment_id][index])
                parts.append({"file": os.path.basename(path), "method": method, "words": len(text.split()), "text": text})
            rows.append({"comment_id": comment_id, "ocr": any(p["method"] == "ocr" for p in parts),
                         "words": sum(p["words"] for p in parts),
                         "attachments": parts,
                         "text": " ".join(p["text"] for p in parts)})
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"{len(rows)} comments, {sum(len(r['attachments']) for r in rows)} attachments, "
          f"{sum(r['ocr'] for r in rows)} read by OCR: {[r['comment_id'] for r in rows if r['ocr']]}")


if __name__ == "__main__":
    main()
