"""Select comments for hand labeling, split them family-wise and assign primary and second readers.

Usage: python3 -I select_for_labeling.py COMMENTS.jsonl OUT_DIR --frozen FROZEN_TEXT.jsonl
       [--n 300] [--pilot 30] [--test 60] [--seed 0]

Steps: read each comment's frozen text (body plus attachment text, from freeze_text.py),
cluster near-duplicate (template) comments, group reworded campaign
letters, draw a stratified sample of distinct texts (one per cluster, so no family spans two
splits), then assign train/dev/test, the pilot, primary readers and second readers following
the team workflow sheet, and write a pilot sheet and a main sheet per person. Template
clusters (5 or more comments) are written once for a base label, and a few non-identical wordings
from each are drawn into the sample to be coded on their own text (VARIANTS_BIG, VARIANTS_SMALL). The keyword
patterns only help find candidates from rare groups to sample; they are not labels.

Families are found in two passes (codebook section 6). Pass 1 joins copy-paste near-duplicates
by 5-word shingle overlap, and a cut-down or extended copy to the text it sits inside. Pass 2 joins
reworded versions of one letter, such as the privacy letters received on 2026-08-05, which share most
of their words but few 5-word runs. It links
texts of similar length by word-level TF-IDF cosine, with a lower bar for texts received the
same day, then joins one campaign's groups across days when their average wording matches.
reworded_families.csv lists what pass 2 joined so the groups can be checked by hand.
"""
import argparse
import csv
import hashlib
import html
import json
import math
import os
import random
import re
from collections import Counter, defaultdict

TEMPLATE_MIN = 5       # near-duplicate clusters at least this big count as templates
JACCARD = 0.6          # shingle overlap that puts two comments in one cluster (codebook pass 1)
CONTAINED = 0.8        # so does a longer text that holds this share of a shorter one's 5-word runs (pass 1 containment check)
CONTAINED_SHARE = 0.1  # if the shorter text is at least this share of the longer one, so a quoted line does not join two authors
CONTAINED_MIN = 10     # and has at least this many 5-word runs
MIN_WORDS = 15         # shorter comments carry too little to label
REWORDED_COSINE = 0.3  # word-level cosine that links two texts received the same day (pass 2)
ANY_DAY_COSINE = 0.6   # word-level cosine that links two texts received on any days
REWORDED_LENGTH = 0.75  # the shorter of two linked texts has at least this share of the longer one's words
CAMPAIGN_MIN = 5       # groups at least this big (in distinct texts) can join across days by average wording
CAMPAIGN_COSINE = 0.6  # cosine between two groups' average wording that joins them across days
LABEL_COLUMNS = ["stance", "arguments", "arguments_evidence", "professional_roles", "personal_roles",
                 "demographics", "roles_evidence", "notes"]  # the 8 codebook fields
PEOPLE = ["beks", "dontavious", "david"]  # the second reader of PEOPLE[i] is PEOPLE[(i + 1) % 3]
BATCHES = [("main1", 15, 5), ("main2", 40, 10), ("main3", 35, 5)]  # name, primary and second reads per person
BATCH_ORDER = ["pilot"] + [name for name, _, _ in BATCHES]
PARTS = {"pilot": ["pilot"], "main": [name for name, _, _ in BATCHES]}  # one sheet per part, so the pilot can be shared first
VARIANTS_BIG = 10      # non-identical wordings drawn from each big template family
VARIANTS_SMALL = 2     # and from every other template family that has any
BIG_FAMILY = 100       # a family with more than this many non-identical wordings is big
LONG_WORDS = 2500      # texts longer than this are dealt out so each person reads about the same amount of them
STRATUM_CAP = {"organization": 60, "rare_candidate": 80}

SELF = r"(i am|i'm|i was|as|retired|former|served as|i work as)\s+(an? |the )?(retired |former |active |veteran |licensed )?"
RARE = {
    "law_enforcement": SELF + (r"(police|law enforcement|sheriff|deputy|detective|special agent|cop\b)"
                               r"|years (in|of) law enforcement|\bmy career in law enforcement"),
    "lawyer": SELF + r"(attorney|lawyer|prosecutor|paralegal)|\bmember of the bar\b|\bi practice law\b",
    "dealer": (r"\b(i|we) (am|are|own|operate|run|have been)\b.{0,60}\b(ffl|dealer|gun (shop|store)|licensee)\b"
               r"|\bas an? (ffl|dealer|licensee)\b"),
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
    template does not blow up the pairwise step or get skipped. Two texts are joined when
    their 5-word runs overlap by JACCARD, or when one is a cut-down or extended copy of the
    other (CONTAINED of the shorter text's runs sit inside the longer one).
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
        shared, (small, large) = len(sets[a] & sets[b]), sorted((len(sets[a]), len(sets[b])))
        excerpt = small >= CONTAINED_MIN and small >= CONTAINED_SHARE * large and shared / small >= CONTAINED
        if shared / len(sets[a] | sets[b]) >= JACCARD or excerpt:
            parent[find(a)] = find(b)
    sizes = defaultdict(int)
    for i, key in enumerate(keys):
        sizes[find(i)] += len(members[key])
    for i, key in enumerate(keys):
        for row_index in members[key]:
            rows[row_index]["cluster"], rows[row_index]["cluster_size"] = find(i), sizes[find(i)]


def words(text):
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def tfidf(docs):
    """Unit-length TF-IDF vectors as dicts (log term frequency, only words in two or more docs)."""
    df = Counter(w for d in docs for w in set(d))
    out = []
    for d in docs:
        v = {w: (1 + math.log(c)) * math.log(len(docs) / df[w]) for w, c in Counter(d).items() if df[w] > 1}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out.append({w: x / norm for w, x in v.items()})
    return out


def cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def centroid(vecs):
    total = Counter()
    for v in vecs:
        total.update(v)
    norm = math.sqrt(sum(x * x for x in total.values())) or 1.0
    return {w: x / norm for w, x in total.items()}


def group_reworded(rows):
    """Pass 2: join pass-1 families that are reworded versions of one letter.

    Compares one text per family (texts under MIN_WORDS are left alone). Two families with
    lengths within REWORDED_LENGTH are linked when their word-level cosine is at least
    ANY_DAY_COSINE, or at least REWORDED_COSINE if they were received the same day. Texts from
    two different named organizations are never linked. Groups of CAMPAIGN_MIN or more are then
    joined across days when their average wording reaches CAMPAIGN_COSINE. Updates cluster and
    cluster_size and returns one review row per family pass 2 changed.
    """
    first = {}
    for r in rows:
        first.setdefault(r["cluster"], r)
    fams = [r for r in first.values() if len(r["text"].split()) >= MIN_WORDS]
    toks = [words(r["text"]) for r in fams]
    vecs = tfidf(toks)
    parent = list(range(len(fams)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in range(len(fams)):
        for b in range(a + 1, len(fams)):
            la, lb = len(toks[a]), len(toks[b])
            if min(la, lb) / max(la, lb) < REWORDED_LENGTH:
                continue
            org_a, org_b = fams[a].get("organization"), fams[b].get("organization")
            if org_a and org_b and org_a != org_b:
                continue  # two named organizations are two authors, however alike their cover notes are
            c = cosine(vecs[a], vecs[b])
            day = fams[a].get("received")
            same_day = bool(day) and day == fams[b].get("received")  # a missing date is unknown, not the same day
            if c >= ANY_DAY_COSINE or (same_day and c >= REWORDED_COSINE):
                parent[find(a)] = find(b)

    groups = defaultdict(list)
    for i in range(len(fams)):
        groups[find(i)].append(i)
    big = [m for m in groups.values() if len(m) >= CAMPAIGN_MIN]
    cents = [centroid([vecs[i] for i in m]) for m in big]
    for a in range(len(big)):
        for b in range(a + 1, len(big)):
            if cosine(cents[a], cents[b]) >= CAMPAIGN_COSINE:
                parent[find(big[a][0])] = find(big[b][0])

    new_id = {fams[i]["cluster"]: fams[find(i)]["cluster"] for i in range(len(fams))}
    for r in rows:
        r["cluster"] = new_id.get(r["cluster"], r["cluster"])
    sizes = Counter(r["cluster"] for r in rows)
    for r in rows:
        r["cluster_size"] = sizes[r["cluster"]]

    joined = defaultdict(list)
    for i in range(len(fams)):
        joined[fams[find(i)]["cluster"]].append(fams[i])
    review = []
    for cid, members in joined.items():
        if len(members) > 1:
            days = sorted({m.get("received", "") for m in members})
            review.append({"cluster_id": cid, "families_joined": len(members), "cluster_size": sizes[cid],
                           "received": ";".join(days), "text": members[0]["text"]})
    return sorted(review, key=lambda x: -x["cluster_size"])


def spread(items, k, load, second=False):
    """Split items into k equal chunks, giving each long text to the person with the least long text so far.

    When second is true the next person reads each text too, so their load counts as well.
    """
    size = len(items) // k
    chunks = [[] for _ in range(k)]
    def words_of(r):
        return len(r["text"].split())

    for r in sorted((r for r in items if words_of(r) > LONG_WORDS), key=lambda r: -words_of(r)):
        i = min((i for i in range(k) if len(chunks[i]) < size), key=lambda i: load[i] + (load[(i + 1) % k] if second else 0))
        chunks[i].append(r)
        load[i] += words_of(r)
        if second:
            load[(i + 1) % k] += words_of(r)
    for r in (r for r in items if words_of(r) <= LONG_WORDS):
        next(c for c in chunks if len(c) < size).append(r)
    return chunks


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
    ap.add_argument("--frozen", required=True)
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

    frozen = {}
    with open(args.frozen, encoding="utf-8") as fh:
        for rec in map(json.loads, fh):
            if rec["record_status"] == "ready":
                frozen.update({cid: rec["text"] for cid in rec["submission_ids"]})
    rows, left_out = [], 0
    with open(args.comments, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a file still being written can end mid-line
            if rec["id"] not in frozen:
                left_out += 1
                continue
            rows.append({"comment_id": rec["id"], "organization": rec.get("organization"),
                         "text": frozen[rec["id"]], "received": (rec.get("receiveDate") or "")[:10]})
    cluster(rows)
    reworded = group_reworded(rows)

    templates = [r for r in rows if r["cluster_size"] >= TEMPLATE_MIN]
    short = [r for r in rows if r["cluster_size"] < TEMPLATE_MIN and len(r["text"].split()) < MIN_WORDS]
    candidates = [r for r in rows if r["cluster_size"] < TEMPLATE_MIN and len(r["text"].split()) >= MIN_WORDS]
    by_family = defaultdict(lambda: defaultdict(list))
    for r in templates:
        by_family[r["cluster"]][r["text"]].append(r)
    bundles = []
    for texts in by_family.values():
        base = max(texts, key=lambda t: (len(texts[t]), t))
        wordings = sorted((t for t in texts if t != base), key=lambda t: texts[t][0]["comment_id"])
        take = VARIANTS_BIG if len(wordings) > BIG_FAMILY else VARIANTS_SMALL
        bundle = [texts[t][0] for t in rng.sample(wordings, min(take, len(wordings)))]
        for r in bundle:
            r.update(stratum="template_variant", big=len(wordings) > BIG_FAMILY, family_texts=len(wordings),
                     weight=round(len(wordings) / len(bundle), 4))
        if bundle:
            bundles.append(bundle)
    rng.shuffle(candidates)
    pool = list({r["cluster"]: r for r in reversed(candidates)}.values())  # one random text per family
    for r in pool:
        r["stratum"] = stratum(r)
    by_stratum = defaultdict(list)
    for r in pool:
        by_stratum[r["stratum"]].append(r)

    chosen = [r for bundle in bundles for r in bundle]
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
        if r["stratum"] != "template_variant":
            r["weight"] = round(len(by_stratum[r["stratum"]]) / picked[r["stratum"]], 4)

    singles = [r for r in chosen if r["stratum"] != "template_variant"]
    pilot = [r for r in singles if len(r["text"].split()) <= LONG_WORDS][:args.pilot]  # a pilot is for quick calibration
    pilot_ids = {r["comment_id"] for r in pilot}
    rest_singles = [r for r in singles if r["comment_id"] not in pilot_ids]
    rng.shuffle(bundles)
    side = {"train": [], "dev": [], "test": []}  # a family's variants stay together; big families go to train
    for bundle in (b for b in bundles if b[0]["big"]):
        side["train"] += bundle
    for i, bundle in enumerate(b for b in bundles if not b[0]["big"]):
        side[("train", "dev", "test")[i % 3]] += bundle
    n_test, n_dev = args.test - len(side["test"]), args.test - len(side["dev"])
    side["test"] += rest_singles[:n_test]
    not_test = pilot + rest_singles[n_test:]
    side["dev"] += rng.sample(not_test, n_dev)
    split_of = {r["comment_id"]: name for name, rows_ in side.items() for r in rows_}
    for r in chosen:
        r["split"] = split_of.get(r["comment_id"], "train")
        r["pilot"] = "yes" if r["comment_id"] in pilot_ids else "no"
        r["primary"] = r["second"] = r["primary_batch"] = r["second_batch"] = ""
    test = [r for r in chosen if r["split"] == "test"]
    other = [r for r in chosen if r["comment_id"] not in pilot_ids and r["split"] != "test"]
    load = [0] * k
    groups = ((pilot, True), (test, True), (other, False))
    pilot_chunks, test_chunks, other_chunks = (spread(group, k, load, second) for group, second in groups)
    for chunk in pilot_chunks + test_chunks + other_chunks:
        rng.shuffle(chunk)
    for i, person in enumerate(PEOPLE):
        second = PEOPLE[(i + 1) % k]
        mine_pilot, mine_test = pilot_chunks[i], test_chunks[i]
        mine_main = mine_test + other_chunks[i]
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
               "primary", "primary_batch", "second", "second_batch", "weight", "family_texts"])

    seen, template_rows = set(), []
    for r in sorted(templates, key=lambda x: -x["cluster_size"]):
        if r["cluster"] not in seen:
            seen.add(r["cluster"])
            template_rows.append({**r, "cluster_id": r["cluster"]})
    write_csv(os.path.join(args.out_dir, "template_clusters.csv"), template_rows,
              ["cluster_id", "cluster_size", "text"] + LABEL_COLUMNS)
    stratum_of = {r["cluster"]: r["stratum"] for r in pool}
    population = [{"comment_id": r["comment_id"], "cluster": r["cluster"], "cluster_size": r["cluster_size"],
                   "text_id": hashlib.md5(r["text"].encode()).hexdigest()[:12],
                   "kind": ("template" if r["cluster_size"] >= TEMPLATE_MIN
                            else "pool" if len(r["text"].split()) >= MIN_WORDS else "short"),
                   "stratum": stratum_of.get(r["cluster"], "")} for r in rows]
    write_csv(os.path.join(args.out_dir, "population.csv"), population,
              ["comment_id", "cluster", "cluster_size", "text_id", "kind", "stratum"])
    write_csv(os.path.join(args.out_dir, "reworded_families.csv"), reworded,
              ["cluster_id", "families_joined", "cluster_size", "received", "text"])

    print(f"comments read: {len(rows)} ({left_out} left out: quarantined or not in the frozen text)")
    print(f"reworded pass joined {sum(r['families_joined'] for r in reworded)} pass-1 families into "
          f"{len(reworded)} (largest: {', '.join(str(r['cluster_size']) for r in reworded[:5])} comments)")
    print(f"in template clusters (size>={TEMPLATE_MIN}): {len(templates)} "
          f"({100 * len(templates) / len(rows):.0f}%) in {len(template_rows)} clusters")
    print(f"unique but under {MIN_WORDS} words: {len(short)}")
    print("distinct families available by stratum: "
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
