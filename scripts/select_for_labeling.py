"""Select comments for hand labeling, split them family-wise and assign primary and second readers.

Usage: python3 -I select_for_labeling.py COMMENTS.jsonl OUT_DIR [--n 300] [--pilot 30] [--test 60] [--seed 0]

Steps: clean text, cluster near-duplicate (template) comments, draw a stratified sample of
distinct texts (one per cluster, so no family spans two splits), then assign train/dev/test,
the pilot, primary readers and second readers following the team workflow sheet, and write
a pilot sheet and a main sheet per person. Template
clusters are written once for a single label that applies to every member. The keyword
patterns only help find candidates from rare groups to sample; they are not labels.
"""
import argparse
import csv
import html
import json
import os
import random
import re
from collections import defaultdict

TEMPLATE_MIN = 5       # near-duplicate clusters at least this big count as templates
JACCARD = 0.7          # shingle overlap that puts two comments in one cluster
MIN_WORDS = 15         # shorter comments carry too little to label
LABEL_COLUMNS = ["stance", "arguments", "arguments_evidence", "roles", "roles_evidence", "notes"]
PEOPLE = ["beks", "dontavious", "david"]  # the second reader of PEOPLE[i] is PEOPLE[(i + 1) % 3]
BATCHES = [("main1", 15, 5), ("main2", 40, 10), ("main3", 35, 5)]  # name, primary and second reads per person
BATCH_ORDER = ["pilot"] + [name for name, _, _ in BATCHES]
PARTS = {"pilot": ["pilot"], "main": [name for name, _, _ in BATCHES]}  # one sheet per part, so the pilot can be shared first
STRATUM_CAP = {"organization": 60, "rare_candidate": 80}

SELF = r"(i am|i'm|i was|as|retired|former|served as|i work as)\s+(an? |the )?(retired |former |active |veteran |licensed )?"
RARE = {
    "law_enforcement": SELF + r"(police|law enforcement|sheriff|deputy|detective|special agent|cop\b)|years (in|of) law enforcement|\bmy career in law enforcement",
    "lawyer": SELF + r"(attorney|lawyer|prosecutor|paralegal)|\bmember of the bar\b|\bi practice law\b",
    "dealer": r"\b(i|we) (am|are|own|operate|run|have been)\b.{0,60}\b(ffl|dealer|gun (shop|store)|licensee)\b|\bas an? (ffl|dealer|licensee)\b",
    "victim": r"\b(survivor|lost my|my (son|daughter|brother|sister|husband|wife|friend)\b.{0,40}\b(shot|killed|died|suicide))",
    "veteran": r"\b(i am|i'm|as) an? (veteran|retired (marine|soldier))",
}


def clean(text):
    """Strip HTML tags and entities and collapse whitespace."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def shingles(text, size=5):
    """Return the set of overlapping word n-grams of lowercased, punctuation-free text."""
    words = re.sub(r"[^a-z0-9 ]", "", text.lower()).split()
    return {" ".join(words[i:i + size]) for i in range(max(1, len(words) - size + 1))}


def cluster(rows):
    """Union-find near-duplicate clustering; sets row['cluster'] and row['cluster_size'].

    Exact copies are collapsed first and only distinct texts are compared, so a huge
    template does not blow up the pairwise step or get skipped.
    """
    key_of = [" ".join(re.sub(r"[^a-z0-9 ]", "", r["text"].lower()).split()) for r in rows]
    members = defaultdict(list)
    for i, key in enumerate(key_of):
        members[key].append(i)
    keys = list(members)
    parent = list(range(len(keys)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    sets = [shingles(k) for k in keys]
    index = defaultdict(list)
    for i, s in enumerate(sets):
        for g in s:
            index[g].append(i)
    pairs = set()
    for ids in index.values():
        if len(ids) > 1:
            pairs.update((a, b) for k, a in enumerate(ids) for b in ids[k + 1:])
    for a, b in pairs:
        if len(sets[a] & sets[b]) / len(sets[a] | sets[b]) >= JACCARD:
            parent[find(a)] = find(b)
    sizes = defaultdict(int)
    for i, key in enumerate(keys):
        sizes[find(i)] += len(members[key])
    for i, key in enumerate(keys):
        for row_index in members[key]:
            rows[row_index]["cluster"], rows[row_index]["cluster_size"] = find(i), sizes[find(i)]


def stratum(row):
    """Name the sampling stratum for a unique comment."""
    if row.get("organization"):
        return "organization"
    low = row["text"].lower()
    hits = [name for name, pat in RARE.items() if re.search(pat, low)]
    row["rare_hits"] = ",".join(hits)
    return "rare_candidate" if hits else "other"


def write_csv(path, rows, fields):
    """Write rows to CSV with the given columns, ignoring extra keys."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("comments")
    ap.add_argument("out_dir")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--pilot", type=int, default=30)
    ap.add_argument("--test", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    k = len(PEOPLE)
    main_each = (args.n - args.pilot) // k
    assert args.pilot % k == 0 and args.test % k == 0 and (args.n - args.pilot) % k == 0
    assert main_each == sum(b[1] for b in BATCHES) and args.test // k == sum(b[2] for b in BATCHES)

    rows = []
    with open(args.comments, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a file still being written can end mid-line
            rows.append({"comment_id": rec["id"], "organization": rec.get("organization"),
                         "text": clean(rec.get("comment"))})
    cluster(rows)

    templates = [r for r in rows if r["cluster_size"] >= TEMPLATE_MIN]
    short = [r for r in rows if r["cluster_size"] < TEMPLATE_MIN and len(r["text"].split()) < MIN_WORDS]
    candidates = [r for r in rows if r["cluster_size"] < TEMPLATE_MIN and len(r["text"].split()) >= MIN_WORDS]
    rng.shuffle(candidates)
    pool = list({r["cluster"]: r for r in reversed(candidates)}.values())  # one random text per family
    for r in pool:
        r["stratum"] = stratum(r)
    by_stratum = defaultdict(list)
    for r in pool:
        by_stratum[r["stratum"]].append(r)

    chosen = []
    for name, cap in STRATUM_CAP.items():
        rng.shuffle(by_stratum[name])
        chosen += by_stratum[name][:min(cap, args.n // k)]
    taken = {r["comment_id"] for r in chosen}
    rest = [r for r in pool if r["comment_id"] not in taken]
    rng.shuffle(rest)
    chosen += rest[:max(0, args.n - len(chosen))]
    chosen = chosen[:args.n]
    rng.shuffle(chosen)
    picked = defaultdict(int)
    for r in chosen:
        picked[r["stratum"]] += 1
    for r in chosen:
        r["weight"] = round(len(by_stratum[r["stratum"]]) / picked[r["stratum"]], 4)

    pilot, rest = chosen[:args.pilot], chosen[args.pilot:]
    test, other = rest[:args.test], rest[args.test:]
    dev_ids = {r["comment_id"] for r in rng.sample(pilot + other, args.test)}
    for r in chosen:
        r["split"] = "test" if r in test else "dev" if r["comment_id"] in dev_ids else "train"
        r["pilot"] = "yes" if r in pilot else "no"
        r["primary"] = r["second"] = r["primary_batch"] = r["second_batch"] = ""
    for i, person in enumerate(PEOPLE):
        second = PEOPLE[(i + 1) % k]
        mine_pilot = pilot[i * args.pilot // k:(i + 1) * args.pilot // k]
        mine_test = test[i * args.test // k:(i + 1) * args.test // k]
        mine_main = mine_test + other[i * (main_each - len(mine_test)):(i + 1) * (main_each - len(mine_test))]
        for r in mine_pilot:
            r.update(primary=person, second=second, primary_batch="pilot", second_batch="pilot")
        start = second_start = 0
        for name, n_primary, n_second in BATCHES:
            for r in mine_main[start:start + n_primary]:
                r.update(primary=person, primary_batch=name)
            for r in mine_test[second_start:second_start + n_second]:
                r.update(second=second, second_batch=name)
            start += n_primary
            second_start += n_second

    os.makedirs(args.out_dir, exist_ok=True)
    for person in PEOPLE:
        sheet = [{**r, "batch": r[f"{role}_batch"], "role": role}
                 for r in chosen for role in ("primary", "second") if r[role] == person]
        rng.shuffle(sheet)
        sheet.sort(key=lambda r: BATCH_ORDER.index(r["batch"]))
        for part, batches in PARTS.items():
            part_rows = [r for r in sheet if r["batch"] in batches]
            write_csv(os.path.join(args.out_dir, f"labeler_{person}_{part}.csv"), part_rows,
                      ["comment_id", "batch", "role", "text"] + LABEL_COLUMNS)
            print(f"{person} {part}: {sum(r['role'] == 'primary' for r in part_rows)} primary, "
                  f"{sum(r['role'] == 'second' for r in part_rows)} second")
    write_csv(os.path.join(args.out_dir, "assignments.csv"), chosen,
              ["comment_id", "cluster", "cluster_size", "stratum", "rare_hits", "organization", "split", "pilot",
               "primary", "primary_batch", "second", "second_batch", "weight"])

    seen, template_rows = set(), []
    for r in sorted(templates, key=lambda x: -x["cluster_size"]):
        if r["cluster"] not in seen:
            seen.add(r["cluster"])
            template_rows.append({**r, "cluster_id": r["cluster"]})
    write_csv(os.path.join(args.out_dir, "template_clusters.csv"), template_rows,
              ["cluster_id", "cluster_size", "text"] + LABEL_COLUMNS)

    print(f"comments read: {len(rows)}")
    print(f"in template clusters (size>={TEMPLATE_MIN}): {len(templates)} "
          f"({100 * len(templates) / len(rows):.0f}%) in {len(template_rows)} clusters")
    print(f"unique but under {MIN_WORDS} words: {len(short)}")
    print(f"distinct families available by stratum: "
          + ", ".join(f"{name}={len(v)}" for name, v in sorted(by_stratum.items())))
    print(f"selected {len(chosen)}: " + ", ".join(f"{name}={v}" for name, v in sorted(picked.items())))
    for split in ("train", "dev", "test"):
        part = [r for r in chosen if r["split"] == split]
        print(f"{split}: {len(part)} (" + ", ".join(
            f"{name}={sum(r['stratum'] == name for r in part)}" for name in sorted(picked)) + ")")
    hits = defaultdict(int)
    for r in pool:
        for h in filter(None, r.get("rare_hits", "").split(",")):
            hits[h] += 1
    print("rare-group keyword candidates among distinct families: "
          + ", ".join(f"{name}={v}" for name, v in sorted(hits.items())))


if __name__ == "__main__":
    main()
