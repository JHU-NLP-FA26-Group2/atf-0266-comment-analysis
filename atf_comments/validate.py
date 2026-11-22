"""Check one annotation against the codebook's 8-field contract (sections 2 and 8.1).

An annotation is a dict with exactly the 8 keys in labels.FIELDS: the three buckets and
arguments are lists, the rest are strings. validate() returns a list of problems (empty when
the annotation passes), so the notebook can show them before saving and the LLM code can
count them as compliance failures.

Evidence strings hold entries like [label]: "verbatim quote" joined by " || ". Inside a quote,
\\" stands for a double quote and \\\\ for a backslash; format_evidence() writes that escaping
and parse_evidence() reads it, so a " || " inside a quote never splits an entry. "N/A" is the
only way to write empty evidence.

    python -m atf_comments.validate SHEET.csv     checks every labeled row of a sheet
"""
import argparse
import re

from .labels import ARGUMENTS, BUCKETS, FIELDS, MULTI, NONE_DISCLOSED, STANCES, join_labels

NA = "N/A"
DELIM = " || "
DEALER_KINDS = {"storefront", "online", "both", "unspecified"}
BEREAVEMENT_KINDS = {"firearm", "suicide_unspecified_method", "violence_unspecified_weapon", "suicide_nonfirearm",
                     "violence_nonfirearm"}
ORG_KINDS = {"advocacy_group", "trade_association", "professional_association", "business_entity",
             "government_entity", "other", "unspecified"}
NOTE_TAGS = {"dealer", "buyer", "bereavement", "org", "other_arg", "other_prof", "other_pers", "other_demo",
             "arguments", "flag"}
# a selected label that needs a note tag, and the note tag
REQUIRED_NOTE = {"dealer": "dealer", "bereaved": "bereavement", "other": "other_arg",
                 "other_professional": "other_prof", "other_personal": "other_pers",
                 "other_demographic": "other_demo"}

_ENTRY = re.compile(r'\s*\[([^\]"]+)\]:\s*"')
_SEP = re.compile(r"\s*\|\|\s*")
_NOTE = re.compile(r"\[([a-z_]+):\s*([^\]]*)\]")


def quote(text):
    """A quote for an evidence string: escapes backslashes and double quotes, keeps every other character."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def format_evidence(entries):
    """[(label, verbatim text), ...] to an evidence string, or "N/A" when there are none."""
    return DELIM.join(f"[{label}]: {quote(text)}" for label, text in entries) or NA


def parse_evidence(value):
    """An evidence string to [(label, verbatim text), ...]. "N/A" gives []. Raises ValueError if malformed."""
    s = (value or "").strip()
    if s == NA:
        return []
    if not s:
        raise ValueError(f'evidence is blank (write {NA} when there is none)')
    entries, i = [], 0
    while True:
        m = _ENTRY.match(s, i)
        if not m:
            raise ValueError(f'evidence entry {len(entries) + 1} does not start with [label]: "  (near: {s[i:i + 40]!r})')
        j, buf = m.end(), []
        while True:
            if j >= len(s):
                raise ValueError(f"evidence entry {len(entries) + 1} has no closing quote")
            if s[j] == "\\" and j + 1 < len(s) and s[j + 1] in '"\\':
                buf.append(s[j + 1])
                j += 2
            elif s[j] == '"':
                break
            else:
                buf.append(s[j])
                j += 1
        entries.append((m.group(1).strip(), "".join(buf)))
        j += 1
        if not s[j:].strip():
            return entries
        sep = _SEP.match(s, j)
        if not sep:
            raise ValueError(f'expected " || " after evidence entry {len(entries)}  (near: {s[j:j + 40]!r})')
        i = sep.end()


def parse_notes(value):
    """Notes to [(tag, value), ...]. Raises ValueError for text outside [tag: value] items."""
    s = value or ""
    leftover = _NOTE.sub("", s).strip()
    if leftover:
        raise ValueError(f"notes can only hold [tag: value] items; found {leftover[:40]!r}")
    return [(t, v.strip()) for t, v in _NOTE.findall(s)]


def validate(record, text):
    """Problems with one annotation of the given source text, as a list of messages (empty if it passes)."""
    problems = []
    keys = set(record) if isinstance(record, dict) else set()
    if keys != set(FIELDS):
        missing, extra = [k for k in FIELDS if k not in keys], sorted(keys - set(FIELDS))
        return [f"needs exactly the 8 fields; missing {missing}, extra {extra}"]

    if record["stance"] not in STANCES:
        problems.append(f"stance must be one of {STANCES}, got {record['stance']!r}")

    selected = {}
    for field, labels in MULTI.items():
        vals = record[field]
        if not isinstance(vals, list) or not all(isinstance(v, str) for v in vals):
            problems.append(f"{field} must be a list of labels")
            selected[field] = []
            continue
        if len(set(vals)) != len(vals):
            problems.append(f"{field} repeats a label")
        allowed = labels if field == "arguments" else labels + [NONE_DISCLOSED]
        bad = [v for v in vals if v not in allowed]
        if bad:
            problems.append(f"{field} has unknown labels {bad}")
        if field in BUCKETS:
            if not vals:
                problems.append(f"{field} needs at least one label ({NONE_DISCLOSED} if nothing is disclosed)")
            elif NONE_DISCLOSED in vals and len(vals) > 1:
                problems.append(f"{NONE_DISCLOSED} cannot be combined with other {field}")
        selected[field] = [v for v in vals if v in labels]

    for ev_field, fields in [("arguments_evidence", ["arguments"]), ("roles_evidence", list(BUCKETS))]:
        value = record[ev_field]
        if not isinstance(value, str):
            problems.append(f"{ev_field} must be a string")
            continue
        wanted = [lab for f in fields for lab in selected[f]]
        if not wanted:
            if value.strip() != NA:
                problems.append(f"{ev_field} must be {NA} when no label needs evidence")
            continue
        try:
            entries = parse_evidence(value)
        except ValueError as e:
            problems.append(f"{ev_field}: {e}")
            continue
        if not entries:
            problems.append(f"{ev_field} is {NA} but {', '.join(wanted)} need quotes")
            continue
        for label, quoted in entries:
            if label not in wanted:
                problems.append(f"{ev_field} quotes [{label}], which is not a selected label here")
            if not quoted:
                problems.append(f"{ev_field} has an empty quote for [{label}]")
            elif quoted not in text:
                problems.append(f"{ev_field} quote for [{label}] is not in the comment word for word: {quoted[:60]!r}")
        missing = [lab for lab in wanted if lab not in {lab2 for lab2, _ in entries}]
        if missing:
            problems.append(f"{ev_field} has no quote for {missing}")

    if not isinstance(record["notes"], str):
        return problems + ["notes must be a string"]
    try:
        notes = parse_notes(record["notes"])
    except ValueError as e:
        return problems + [str(e)]
    tags = {}
    for tag, value in notes:
        tags.setdefault(tag, []).append(value)
        if tag not in NOTE_TAGS:
            problems.append(f"notes has an unknown tag [{tag}: ...]")
        elif not value:
            problems.append(f"notes tag [{tag}: ...] is empty")
    all_selected = {lab for labs in selected.values() for lab in labs}
    for label, tag in REQUIRED_NOTE.items():
        if label in all_selected and tag not in tags:
            problems.append(f"{label} needs a [{tag}: ...] note")
        if tag in tags and label not in all_selected:
            problems.append(f"notes has [{tag}: ...] but {label} is not selected")
    for tag, kinds in [("dealer", DEALER_KINDS), ("bereavement", BEREAVEMENT_KINDS), ("org", ORG_KINDS)]:
        for value in tags.get(tag, []):
            if value and value not in kinds:
                problems.append(f"[{tag}: {value}] must be one of {sorted(kinds)}")
    for value in tags.get("buyer", []):
        if value != "first_time":
            problems.append("[buyer: ...] can only be [buyer: first_time]")
    if "buyer" in tags and "prospective_buyer" not in all_selected:
        problems.append("notes has [buyer: first_time] but prospective_buyer is not selected")
    no_args = not selected["arguments"] and isinstance(record["arguments"], list) and not record["arguments"]
    if no_args and tags.get("arguments") != ["none"]:
        problems.append("arguments is empty, so notes needs [arguments: none]")
    if "arguments" in tags and not no_args:
        problems.append("notes has [arguments: ...] but arguments is not empty")
    return problems


def record_from_row(row):
    """A sheet row (text cells, multi-label cells joined with ";") to an annotation dict."""
    def split(v):
        return [p.strip() for p in str(v or "").split(";") if p.strip()]
    return {f: split(row.get(f)) if f in MULTI else str(row.get(f) or "") for f in FIELDS}


def row_from_record(record):
    """The inverse of record_from_row, with multi-label cells in the codebook order."""
    return {f: join_labels(record[f]) if f in MULTI else record[f] for f in FIELDS}


def main(argv=None):
    import csv

    ap = argparse.ArgumentParser(description="Check every labeled row of a labeling sheet against the codebook.")
    ap.add_argument("sheet")
    args = ap.parse_args(argv)
    with open(args.sheet, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("stance") or "").strip()]
    bad = 0
    for r in rows:
        problems = validate(record_from_row(r), r["text"])
        if problems:
            bad += 1
            print(f"{r['comment_id']}:")
            for p in problems:
                print(f"  - {p}")
    print(f"{len(rows)} labeled rows checked, {bad} with problems")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
