"""Pull public comments for one regulations.gov docket, resumable, in random order.

Usage: python3 -I pull_comments.py DOCUMENT_OBJECT_ID OUT.jsonl [MAX_REQUESTS]
Reads REGULATIONS_GOV_API_KEY from the environment. api.data.gov allows 1000 requests
per rolling hour and blocks a key that exceeds it for an hour, so the script keeps a
reserve: once x-ratelimit-remaining drops below RESERVE it waits between requests.
Rerun to continue; saved comment IDs are skipped.
"""
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

API = "https://api.regulations.gov/v4/comments"
KEY = os.environ["REGULATIONS_GOV_API_KEY"]
RESERVE = 40
WAIT_WHEN_LOW = 120
BLOCK_WAIT = 3600


def get(url):
    """Return (parsed JSON, remaining hourly requests) for one GET, waiting out 429s."""
    req = urllib.request.Request(url, headers={"X-Api-Key": KEY})
    while True:
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp), int(resp.headers.get("x-ratelimit-remaining", "0"))
        except urllib.error.HTTPError as err:
            if err.code != 429:
                raise
            wait = int(err.headers.get("Retry-After", BLOCK_WAIT))
            print(f"429, headers: {dict(err.headers)}; waiting {wait}s", flush=True)
            time.sleep(wait)


def list_ids(object_id):
    """List every comment ID on a document, paging with a stable sort."""
    ids, page, remaining = [], 1, None
    while True:
        url = (f"{API}?filter%5BcommentOnId%5D={object_id}&page%5Bsize%5D=250"
               f"&sort=lastModifiedDate,documentId&page%5Bnumber%5D={page}")
        body, remaining = get(url)
        ids += [row["id"] for row in body["data"]]
        if not body["meta"].get("hasNextPage"):
            return ids, remaining
        page += 1


def main():
    """Fetch every comment of one document into a JSONL file, resuming where an earlier run stopped."""
    object_id, out_path = sys.argv[1], sys.argv[2]
    budget = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    ids, remaining = list_ids(object_id)
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            done = {json.loads(line)["id"] for line in fh}
    todo = [i for i in ids if i not in done]
    random.Random(0).shuffle(todo)
    print(f"listed {len(ids)}, saved {len(done)}, to fetch {len(todo)}, quota {remaining}")
    fetched = 0
    with open(out_path, "a", encoding="utf-8") as fh:
        for cid in todo:
            if fetched >= budget:
                break
            if remaining < RESERVE:
                time.sleep(WAIT_WHEN_LOW)
            body, remaining = get(f"{API}/{cid}")
            fh.write(json.dumps({"id": cid, **body["data"]["attributes"]}) + "\n")
            fh.flush()
            fetched += 1
            if fetched % 100 == 0:
                print(f"saved {len(done) + fetched}/{len(ids)}, quota {remaining}", flush=True)
    print(f"fetched {fetched} this run, quota left {remaining}, total saved {len(done) + fetched}/{len(ids)}")


if __name__ == "__main__":
    main()
