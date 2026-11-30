"""Run the LLM prompt over sampled texts and write a predictions file.

Raw responses are kept in a cache file named after the model and the prompt, so a rerun only
pays for texts it has not seen, and a changed prompt or example set starts a new cache. A
response that still cannot be read after a few tries is written as no discernible stance with
no labels and counted, so every text gets scored.

    python -m atf_comments.llm_run --model MODEL --pilot --out data/predictions
    python -m atf_comments.llm_run --model MODEL --split dev --out data/predictions

No model is fixed in the code. --model names it, --url points the run at another provider or
a local server that takes OpenAI-style chat requests, and --key-env names the variable that
holds its key. The key is read from OPENAI_API_KEY in the environment unless --key-env says
otherwise, and it is never written anywhere.
"""
import argparse
import csv
import hashlib
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter

from . import dataset
from .labels import FIELDS, NONE_DISCLOSED
from .llm_prompt import EXAMPLES, RESPONSE_FORMAT, SYSTEM_PROMPT, USER_TEMPLATE, build_messages, parse_response, to_prediction_row

log = logging.getLogger(__name__)

URL = "https://api.openai.com/v1/chat/completions"
KEY_ENV = "OPENAI_API_KEY"
TRIES = 3             # per text, when a response cannot be read
BUSY = (429, 500, 502, 503)  # the API says try again
UNREAD = {"stance": "no discernible stance", "arguments": [], "arguments_evidence": "N/A",
          "professional_roles": [NONE_DISCLOSED], "personal_roles": [NONE_DISCLOSED], "demographics": [NONE_DISCLOSED],
          "roles_evidence": "N/A", "notes": ""}


def prompt_id(examples=None):
    """Short hash of everything the model is shown besides the comment."""
    shown = [SYSTEM_PROMPT, USER_TEMPLATE, RESPONSE_FORMAT, EXAMPLES if examples is None else examples]
    return hashlib.sha256(json.dumps(shown, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:10]


def openai_client(model, temperature=None, url=URL, waits=(2, 8, 30), key_env=KEY_ENV):
    """complete(messages) -> the response text, from an OpenAI-style chat completions API.

    complete.usage adds up the tokens the API reports. Temperature is only sent if given, since
    some models accept nothing but their default. key_env is the environment variable with the key.
    """
    if not os.environ.get(key_env):
        raise SystemExit(f"put the API key in the {key_env} environment variable first")
    key = os.environ[key_env]
    body = {"model": model, "response_format": RESPONSE_FORMAT}
    if temperature is not None:
        body["temperature"] = temperature

    def complete(messages):
        """Send the messages and return the reply text, waiting and trying again when the API is busy."""
        data = json.dumps({**body, "messages": messages}).encode("utf-8")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        for wait in (*waits, None):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=300) as resp:
                    out = json.load(resp)
                break
            except urllib.error.HTTPError as e:
                if e.code not in BUSY or wait is None:
                    raise
                e.close()
                log.warning("API answered %s, waiting %ss", e.code, wait)
                time.sleep(wait)
        complete.usage.update({k: v for k, v in (out.get("usage") or {}).items() if isinstance(v, int)})
        return out["choices"][0]["message"]["content"]

    complete.usage = Counter()
    return complete


def run(texts, complete, cache, model, examples=None, test_clusters=()):
    """One prediction row per text. Returns (rows, comment_ids whose response could not be read).

    texts has comment_id and text columns. cache is a JSON-lines file of raw responses that is
    read first and added to as new responses come in.
    """
    seen = {}
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as fh:
            seen = {r["comment_id"]: r["raw"] for r in map(json.loads, fh)}
    rows, unread = [], []
    with open(cache, "a", encoding="utf-8") as fh:
        for cid, text in zip(texts["comment_id"], texts["text"], strict=True):
            raw, parsed, error = seen.get(cid), None, ""
            for _ in range(TRIES):
                fresh = raw is None
                if fresh:
                    raw = complete(build_messages(text, examples, test_clusters))
                try:
                    parsed = parse_response(raw, text)
                except (ValueError, TypeError, KeyError) as e:
                    error, raw = str(e), None
                    continue
                if fresh:
                    fh.write(json.dumps({"comment_id": cid, "raw": raw}, ensure_ascii=False) + "\n")
                    fh.flush()
                break
            if parsed is None:
                unread.append(cid)
                parsed = {"record": dict(UNREAD), "problems": [f"unreadable response: {error}"]}
            rows.append(to_prediction_row(cid, parsed, model))
    return rows, unread


def main(argv=None):
    """Run the prompt over the pilot texts or one split and write the predictions file."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="model name sent to the API")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--pilot", action="store_true", help="the 30 pilot texts")
    which.add_argument("--split", choices=["train", "dev", "test"])
    ap.add_argument("--out", default=dataset.PREDICTIONS, help=f"folder for the outputs (default {dataset.PREDICTIONS})")
    ap.add_argument("--assignments", default=dataset.ASSIGNMENTS)
    ap.add_argument("--frozen", default=dataset.FROZEN)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--url", default=URL, help="chat completions address of the provider or local server")
    ap.add_argument("--key-env", default=KEY_ENV, help=f"environment variable that holds the key (default {KEY_ENV})")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    texts = dataset.load_texts(args.assignments, args.frozen)
    test_clusters = set(texts.loc[texts["split"] == "test", "cluster"])
    part = "pilot" if args.pilot else args.split
    texts = texts[texts["pilot"] == "yes"] if args.pilot else texts[texts["split"] == args.split]
    name = f"llm_{re.sub(r'[^A-Za-z0-9._-]+', '-', args.model)}"
    cache = dataset.prediction_file(args.out, f"{name}_{prompt_id()}_responses.jsonl")
    complete = openai_client(args.model, args.temperature, args.url, key_env=args.key_env)
    rows, unread = run(texts, complete, cache, args.model, test_clusters=test_clusters)
    path = dataset.prediction_file(args.out, f"{name}_{part}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, ["comment_id", *FIELDS, "model", "prompt_version", "problems"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    flagged = sum(bool(r["problems"]) for r in rows)
    log.info("wrote %d predictions to %s: %d unreadable, %d with quote or note problems, tokens %s",
             len(rows), path, len(unread), flagged - len(unread), dict(complete.usage))


if __name__ == "__main__":
    main()
