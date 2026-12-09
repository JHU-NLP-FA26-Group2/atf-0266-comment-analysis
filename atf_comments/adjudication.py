"""Adjudication of the double-coded texts: the logs the readers fill in, and the final labels built from them.

Where the two original reads of a text differ, the decision goes in a log and nobody's sheet changes (codebook
section 7.2). One row is one decision: the stance, or one label that only one of the two readers selected. By
default each decision goes to the third coder, the person who did not read that text, so everyone can work on
their own time and the final label is the one two of the three chose. notebooks/adjudicate.ipynb shows a
person their decisions one text at a time and saves the log after each one.

    python -m atf_comments.adjudication packet                              # a log and a reading file per person
    python -m atf_comments.adjudication packet --by pair                    # or one per pair, to settle on a call
    python -m atf_comments.adjudication final --out data/final_labels.csv   # every sampled text
    python -m atf_comments.adjudication final --out data/final_test_labels.csv --split test

A text's final labels are its one read when it was read once, the shared labels when its two reads agree, and
the logged decisions where they differ. Nothing is written while a decision in scope is still open or marked
for discussion. The final file holds labels only. The quotes stay in the sheets and the logs.
"""
import argparse
import csv
import html
import json
import logging
import os
import re
from collections import Counter
from pathlib import Path

from .labels import FINISHED_SHEETS, MULTI, NONE_DISCLOSED, STANCES, join_labels, load_assignments, load_sheets
from .validate import parse_evidence

log = logging.getLogger(__name__)

ASSIGNMENTS = "data/labeling_sheets/assignments.csv"
FOLDER = "data/adjudication"
YES, NO = "yes", "no"
DISCUSS = "discuss"  # a decision someone wants the team to talk through. It stays open.
LOG_COLUMNS = ["part", "comment_id", "field", "label", "primary_reader", "primary_value", "primary_quote",
               "second_reader", "second_value", "second_quote", "final", "supporting_quote", "rule_cited",
               "decided_by", "note"]
FINAL_COLUMNS = ["comment_id", "stance", *MULTI, "readers", "source"]
EVIDENCE = {"arguments": "arguments_evidence", "professional_roles": "roles_evidence",
            "personal_roles": "roles_evidence", "demographics": "roles_evidence"}
PARTS = ["test", "pilot"]  # test first: its decisions are the ones the model scores wait on
NEEDS_NOTE = "(say which in the note)"  # a rule choice that ends this way needs a note
FIXTURE_RULE = f"Appendix A fixture {NEEDS_NOTE}"
OTHER_RULE = f"Other {NEEDS_NOTE}"
# The codebook sections and lock items a decision can cite, per field. The notebook's rule menu comes from here.
# These are the sections that say when a label applies, and the lock items that changed one of them.
RULES = {
    "stance": ["3.1 Decision hierarchy and required vs. optional changes", "3.2 Linguistic anchor table for stance boundaries",
               "Lock item 2: privacy template stance", "Lock item 7: stance tie-breaks (Dec 2)", FIXTURE_RULE, OTHER_RULE],
    "arguments": ["4.1 Inclusion threshold and bidirectionality", "4.2 Boundary rules for the 12 arguments",
                  "2.2 Verbatim evidence and granularity",
                  "Lock item 8: argument thresholds, self-defense boundary and quote rule (Dec 2)", FIXTURE_RULE, OTHER_RULE],
    "professional_roles": ["5.1 General attribution and non-inference", "5.2 Bucket 1: professional_roles",
                           "Lock item 4: unspecified FFL rule", "Lock item 9: role, organization and location edges (Dec 2)",
                           FIXTURE_RULE, OTHER_RULE],
    "personal_roles": ["5.1 General attribution and non-inference", "5.3 Bucket 2: personal_roles",
                       "Lock item 9: role, organization and location edges (Dec 2)", FIXTURE_RULE, OTHER_RULE],
    "demographics": ["5.1 General attribution and non-inference", "5.4 Bucket 3: demographics",
                     "Lock item 3: demographic and gender structure",
                     "Lock item 9: role, organization and location edges (Dec 2)", FIXTURE_RULE, OTHER_RULE],
}
PROMPT_FILE = Path(__file__).parent / "prompts" / "ATF-2026-0266_ZeroShot_Prompt_v1.0_Master.txt"


def reads_by_text(ratings):
    """comment_id -> its rated rows, the primary read first. A text needs exactly one primary read and at most two reads."""
    reads = {}
    for cid, group in ratings[ratings["stance"].notna()].groupby("comment_id"):
        rows = sorted((row for _, row in group.iterrows()), key=lambda r: (r["role"] != "primary", r["annotator"]))
        if len(rows) > 2 or sum(r["role"] == "primary" for r in rows) != 1:
            raise ValueError(f"{cid} has {len(rows)} reads, {sum(r['role'] == 'primary' for r in rows)} of them primary")
        reads[cid] = rows
    return reads


def _quotes(row, field):
    """label -> the reader's quote for it, from the evidence cell of this field ({} when the cell cannot be read)."""
    try:
        return dict(parse_evidence(row[EVIDENCE[field]]))
    except ValueError:
        return {}


def differences(first, second):
    """The decisions two reads of one text leave open: the stance if it differs, and each label only one read has."""
    items = []
    if first["stance"] != second["stance"]:
        items.append({"field": "stance", "label": "", "primary_value": first["stance"], "primary_quote": "",
                      "second_value": second["stance"], "second_quote": ""})
    for field, labels in MULTI.items():
        q1, q2 = _quotes(first, field), _quotes(second, field)
        for label in labels:
            a, b = label in first[field], label in second[field]
            if a != b:
                items.append({"field": field, "label": label, "primary_value": YES if a else NO,
                              "primary_quote": q1.get(label, ""), "second_value": YES if b else NO,
                              "second_quote": q2.get(label, "")})
    return items


def _parts(assignments):
    """comment_id -> "pilot" for a pilot text, otherwise its split."""
    return {cid: "pilot" if pilot == "yes" else split
            for cid, split, pilot in zip(assignments["comment_id"], assignments["split"], assignments["pilot"], strict=True)}


def open_decisions(ratings, assignments):
    """One log row per decision, for every double-coded text whose reads differ, with the columns to fill left blank."""
    parts = _parts(assignments)
    rows = []
    for cid, reads in reads_by_text(ratings).items():
        if len(reads) != 2:
            continue
        first, second = reads
        for item in differences(first, second):
            rows.append({"part": parts.get(cid, ""), "comment_id": cid, "primary_reader": first["annotator"],
                         "second_reader": second["annotator"], **item,
                         "final": "", "supporting_quote": "", "rule_cited": "", "decided_by": "", "note": ""})
    order = {part: i for i, part in enumerate(PARTS)}
    fields = ["stance", *MULTI]
    rows.sort(key=lambda r: (order.get(r["part"], len(order)), r["comment_id"], fields.index(r["field"])))
    return rows


def pair_of(row):
    """The two readers of a log row, in name order, as a pair log's file name uses them."""
    return "_".join(sorted([row["primary_reader"], row["second_reader"]]))


def third_coder(row, people):
    """The one person who did not read the text of a log row."""
    others = [p for p in people if p not in (row["primary_reader"], row["second_reader"])]
    if len(others) != 1:
        raise ValueError(f"a third coder needs exactly three people, and the sheets have {sorted(people)}")
    return others[0]


def what_readers_chose(row, names=False):
    """One sentence on what the two readers chose for a log row, with or without their names."""
    first = row["primary_reader"] if names else "one reader"
    second = row["second_reader"] if names else "the other"
    if row["field"] == "stance":
        return f"{first} chose {row['primary_value']}, {second} chose {row['second_value']}"
    if not names:
        return "one reader chose it, the other did not"
    chose, did_not = (first, second) if row["primary_value"] == YES else (second, first)
    return f"{chose} chose it, {did_not} did not"


def label_definitions(path=PROMPT_FILE):
    """(field, label) -> the label's definition in the team's locked prompt. The notebook shows it beside a decision.

    A stance is filed under the field "stance". The prompt has one numbered heading per field, such as
    2. SUBSTANTIVE ARGUMENTS ("arguments" ...), and under it one line per label: - "label": definition."""
    found, field = {}, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        heading = re.match(r'\d\. [^a-z(]+\("(\w+)"', line)
        if heading:
            field = heading.group(1) if heading.group(1) in ("stance", *MULTI) else None
        entry = re.match(r'- "([^"]+)": (.+)', line)
        if entry and field:
            found[(field, entry.group(1))] = entry.group(2).strip()
    return found


def reader_quote(row):
    """The quote the reader who chose a label gave for it ("" on a stance row or when there is none)."""
    return row["primary_quote"] or row["second_quote"]


def sheet_texts(folders=FINISHED_SHEETS):
    """comment_id -> its text, from the finished sheets. Read with the csv module, so the notebook needs no pandas."""
    csv.field_size_limit(10**8)  # a comment with a long attachment is one very long cell
    texts = {}
    for folder in folders:
        for path in sorted(Path(folder).glob("labeler_*.csv")):
            with open(path, newline="", encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    texts.setdefault(row["comment_id"].strip(), row["text"])
    return texts


def mark_quotes(text, quotes):
    """The text as HTML with each quote highlighted where it first appears. A quote that is not in the text is skipped."""
    spans = sorted((text.find(q), text.find(q) + len(q)) for q in quotes if q and q in text)
    out, at = [], 0
    for start, end in spans:
        if start < at:  # overlaps a quote that is already marked
            continue
        out += [html.escape(text[at:start]), "<mark>", html.escape(text[start:end]), "</mark>"]
        at = end
    return "".join(out) + html.escape(text[at:])


def _md(text):
    """Comment text made safe to show in a Markdown file: symbols escaped and every line break kept."""
    text = re.sub(r"([\\`*_\[\]<>#|~])", r"\\\1", str(text))
    lines = [re.sub(r"^([-=+])", r"\\\1", line.strip()) for line in text.splitlines()]  # no rules, headings or bullets
    return "  \n".join(lines)


def reading_file(rows, reads, who, log_name, names):
    """A Markdown page for one log: each of its texts, what the two readers chose, and the full text."""
    ids = list(dict.fromkeys(r["comment_id"] for r in rows))
    out = [f"# Adjudication reading file for {who}", "",
           f"{len(rows)} decisions on {len(ids)} texts. The decisions go in {log_name}, not in this file.", ""]
    for n, cid in enumerate(ids, 1):
        first, second = reads[cid]
        mine = [r for r in rows if r["comment_id"] == cid]
        out += [f"## {n} of {len(ids)}. {cid} ({mine[0]['part']}, {len(str(first['text']).split())} words)", ""]
        if names:
            out += [f"Primary read {first['annotator']}, second read {second['annotator']}.", ""]
        out += ["Open decisions:", ""]
        for r in mine:
            what = "stance" if r["field"] == "stance" else f"{r['field']}, {r['label']}"
            line = f"- {what}: {what_readers_chose(r, names)}."
            if reader_quote(r):
                line += f" Quote: \"{_md(reader_quote(r))}\""
            out.append(line)
        same = [f"stance {first['stance']}"] if first["stance"] == second["stance"] else []
        same += [f"{field} {join_labels(first[field] & second[field])}" for field in MULTI if first[field] & second[field]]
        out += ["", "Both readers have: " + ("; ".join(same) if same else "nothing in common") + ".", "", "Text:", "",
                _md(first["text"]), ""]
    return "\n".join(out) + "\n"


def write_packet(folder, ratings, assignments, by="third"):
    """Write a blank log and a reading file per person (each gets the texts they did not read), or per pair.

    An existing log is never overwritten.
    """
    folder = Path(folder)
    rows = open_decisions(ratings, assignments)
    people = sorted(set(ratings["annotator"]))
    groups = {}
    for row in rows:
        groups.setdefault(third_coder(row, people) if by == "third" else pair_of(row), []).append(row)
    existing = [str(folder / f"adjudication_{key}.csv") for key in groups if (folder / f"adjudication_{key}.csv").exists()]
    if existing:
        raise FileExistsError(f"these logs are already there and may hold decisions, so nothing was written: {existing}")
    folder.mkdir(parents=True, exist_ok=True)
    reads = reads_by_text(ratings)
    summary = {}
    for key, group in sorted(groups.items()):
        save_log(folder / f"adjudication_{key}.csv", group)
        who = key if by == "third" else " and ".join(key.split("_"))
        page = reading_file(group, reads, who, f"adjudication_{key}.csv", names=by != "third")
        (folder / f"reading_{key}.md").write_text(page, encoding="utf-8")
        texts = Counter(r["part"] for r in {r["comment_id"]: r for r in group}.values())
        summary[key] = {"decisions": len(group), "texts": dict(texts)}
        log.info("wrote %d decisions for %s", len(group), key)
    return summary


def save_log(path, rows):
    """Write a log, through a temporary file so an interrupted save cannot cut it short."""
    with open(f"{path}.tmp", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f"{path}.tmp", path)


def read_log(path):
    """The rows of one log, with the file name and line kept for messages. Blank lines are left out."""
    rows, name = [], Path(path).stem.removeprefix("adjudication_")
    with open(path, newline="", encoding="utf-8-sig") as fh:  # a spreadsheet program may add a byte-order mark
        reader = csv.DictReader(fh)
        missing = [c for c in ("comment_id", "field", "label", "final") if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        for line, row in enumerate(reader, 2):
            cells = {k: (v or "").strip() for k, v in row.items() if k}
            if any(cells.values()):
                rows.append({**cells, "_where": f"{Path(path).name} line {line}", "_log": name})
    return rows


def read_logs(folder):
    """Every row of every adjudication_*.csv in the folder."""
    return [row for path in sorted(Path(folder).glob("adjudication_*.csv")) for row in read_log(path)]


def final_labels(ratings, assignments, log_rows, split=None):
    """(final label rows, summary) for the sampled texts, or for one split.

    Raises ValueError when a log row is wrong: a repeated row, a row for something the readers do not differ on,
    or a final value that is not a stance (stance rows) or yes / no (label rows). Open decisions are not an
    error here. They are counted in the summary, and the caller decides what to do with them.
    """
    reads = reads_by_text(ratings)
    scope = [cid for cid, sp in zip(assignments["comment_id"], assignments["split"], strict=True) if not split or sp == split]
    known = set(assignments["comment_id"])
    problems, decisions = [], {}
    for row in log_rows:
        key = (row["comment_id"], row["field"], row["label"])
        if key in decisions:
            problems.append(f"{row['_where']}: the same decision is also at {decisions[key]['_where']}")
        if row["comment_id"] not in known:
            problems.append(f"{row['_where']}: {row['comment_id']} is not a sampled text")
        decisions[key] = row

    out, used = [], set()
    summary = {"texts": 0, "source": Counter(), "decisions": 0, "open": Counter(), "to_discuss": 0, "decided_by": Counter(),
               "kept_label_without_quote": 0, "without_rule": 0, "no_read": 0}
    for cid in scope:
        if cid not in reads:
            summary["no_read"] += 1
            continue
        first = reads[cid][0]
        labels = {"stance": first["stance"], **{field: set(first[field]) for field in MULTI}}
        source = "one read"
        if len(reads[cid]) == 2:
            second = reads[cid][1]
            items = differences(first, second)
            source = "adjudicated" if items else "two reads agree"
            for item in items:
                key = (cid, item["field"], item["label"])
                row = decisions.get(key)
                used.add(key)
                summary["decisions"] += 1
                final = re.sub(r"\s+", " ", row["final"]).lower() if row else ""
                if final in ("", DISCUSS):
                    summary["open"][row.get("_log", "a log") if row else "not in any log"] += 1
                    summary["to_discuss"] += final == DISCUSS
                    continue
                if item["field"] == "stance":
                    if final not in STANCES:
                        problems.append(f"{row['_where']}: final must be one of {STANCES}, got {row['final']!r}")
                    labels["stance"] = final
                elif final not in (YES, NO):
                    problems.append(f"{row['_where']}: final must be {YES} or {NO}, got {row['final']!r}")
                else:
                    (labels[item["field"]].add if final == YES else labels[item["field"]].discard)(item["label"])
                summary["decided_by"][row.get("decided_by") or "not filled in"] += 1
                summary["without_rule"] += not row.get("rule_cited")
                summary["kept_label_without_quote"] += final == YES and not row.get("supporting_quote")
        summary["texts"] += 1
        summary["source"][source] += 1
        out.append({"comment_id": cid, "stance": labels["stance"],
                    **{field: join_labels(labels[field]) or (NONE_DISCLOSED if field != "arguments" else "") for field in MULTI},
                    "readers": ";".join(r["annotator"] for r in reads[cid]), "source": source})
    in_scope = set(scope)
    for key, row in decisions.items():
        if key not in used and row["comment_id"] in in_scope:
            what = "stance" if row["field"] == "stance" else f"{row['field']} {row['label']}"
            problems.append(f"{row['_where']}: the two reads of {row['comment_id']} do not differ on {what}")
    if problems:
        raise ValueError("the adjudication logs need a fix:\n  " + "\n  ".join(problems))
    summary = {k: dict(v) if isinstance(v, Counter) else int(v) for k, v in summary.items()}
    return out, summary


def main(argv=None):
    """Write the adjudication packet, or build the final labels from the filled logs."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["packet", "final"])
    ap.add_argument("--sheets", nargs="+", default=FINISHED_SHEETS,
                    help=f"folders with the labeler_<name>_<part>.csv sheets (default {' '.join(FINISHED_SHEETS)})")
    ap.add_argument("--assignments", default=ASSIGNMENTS)
    ap.add_argument("--folder", default=FOLDER, help=f"folder with the adjudication logs (default {FOLDER})")
    ap.add_argument("--by", choices=["third", "pair"], default="third",
                    help="packet: a log per person for the texts they did not read (default), or a log per pair")
    ap.add_argument("--split", help="final: only texts in this split, e.g. test")
    ap.add_argument("--out", help="final: the label file to write")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    ratings, assignments = load_sheets(args.sheets), load_assignments(args.assignments)
    if args.command == "packet":
        print(json.dumps(write_packet(args.folder, ratings, assignments, args.by), indent=2))
        return 0
    if not args.out:
        ap.error("final needs --out")
    rows, summary = final_labels(ratings, assignments, read_logs(args.folder), args.split)
    print(json.dumps(summary, indent=2))
    if summary["open"] or summary["no_read"]:
        log.error("nothing written: %d decisions are still open (%d of them marked for discussion) and %d texts have no read",
                  sum(summary["open"].values()), summary["to_discuss"], summary["no_read"])
        return 1
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FINAL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    log.info("wrote %d texts to %s", len(rows), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
