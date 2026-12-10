import io
import json
from pathlib import Path

import pandas as pd
import pytest

from atf_comments import llm_run
from atf_comments.labels import load_labels
from atf_comments.llm_prompt import RESPONSE_FORMAT

CASES = {f["id"]: f for f in json.loads((Path(__file__).parent / "fixtures" / "codebook_v1.0_fixtures.json")
                                        .read_text(encoding="utf-8"))["fixtures"]}
TEXTS = pd.DataFrame({"comment_id": ["G01", "G04", "G12"], "text": [CASES[c]["comment"] for c in ("G01", "G04", "G12")]})


class Fake:
    """Stands in for the API: answers each comment with its codebook example, after any bad replies queued for it."""

    def __init__(self, bad=None):
        """bad maps a comment_id to the unreadable replies it gets first."""
        self.calls, self.bad = [], dict(bad or {})

    def __call__(self, messages):
        """Note which comment was asked about, then answer with a queued bad reply or its codebook example."""
        cid = next(c for c in TEXTS["comment_id"] if CASES[c]["comment"] in messages[-1]["content"])
        self.calls.append(cid)
        if self.bad.get(cid):
            return self.bad[cid].pop(0)
        return json.dumps(CASES[cid]["annotation"])


def test_every_text_gets_a_row_and_a_rerun_asks_for_nothing_new(tmp_path):
    """Every text gets a clean row, a rerun reads the cache and calls nothing, and the file loads like any prediction file."""
    cache, fake = tmp_path / "responses.jsonl", Fake()
    rows, unread = llm_run.run(TEXTS, fake, cache, "some-model")
    assert fake.calls == ["G01", "G04", "G12"] and unread == [] and all(r["problems"] == "" for r in rows)
    again = Fake()
    assert llm_run.run(TEXTS, again, cache, "some-model") == (rows, []) and again.calls == []
    pd.DataFrame(rows).to_csv(tmp_path / "pred.csv", index=False)
    pred = load_labels(tmp_path / "pred.csv")  # the file scoring.py reads
    assert list(pred["stance"]) == [CASES[c]["annotation"]["stance"] for c in TEXTS["comment_id"]]
    assert set(pred["model"]) == {"some-model"}


def test_an_unreadable_response_is_asked_for_again_and_kept_out_of_the_cache(tmp_path):
    """Two bad replies for one text are retried until a good one, and only readable responses reach the cache."""
    cache = tmp_path / "responses.jsonl"
    fake = Fake({"G04": ["not json", json.dumps({"stance": "oppose"})]})
    rows, unread = llm_run.run(TEXTS, fake, cache, "some-model")
    assert fake.calls == ["G01", "G04", "G04", "G04", "G12"] and unread == []
    assert rows[1]["stance"] == CASES["G04"]["annotation"]["stance"]
    assert len(cache.read_text(encoding="utf-8").splitlines()) == 3  # only the three readable responses


def test_a_text_that_never_gets_a_readable_response_is_written_as_no_stance_and_counted(tmp_path):
    """After TRIES bad replies the text is written as no discernible stance, reported as unread, and asked for again next run."""
    fake = Fake({"G04": ["not json"] * llm_run.TRIES})
    rows, unread = llm_run.run(TEXTS, fake, tmp_path / "responses.jsonl", "some-model")
    assert unread == ["G04"] and fake.calls.count("G04") == llm_run.TRIES
    assert rows[1]["stance"] == "no discernible stance" and rows[1]["arguments"] == ""
    assert rows[1]["professional_roles"] == "none disclosed" and rows[1]["problems"].startswith("unreadable response")
    later = Fake()
    assert llm_run.run(TEXTS, later, tmp_path / "responses.jsonl", "some-model")[1] == [] and later.calls == ["G04"]


def test_a_changed_example_set_gets_its_own_cache_name():
    """The prompt id is the same with no examples and changes when an example is added."""
    example = {"cluster": "77", "text": CASES["G04"]["comment"], "output": CASES["G04"]["annotation"]}
    assert llm_run.prompt_id() == llm_run.prompt_id([]) != llm_run.prompt_id([example])


def test_few_shot_examples_from_test_families_stop_the_run(tmp_path):
    """An example from a test family raises an error."""
    example = {"cluster": "77", "text": CASES["G04"]["comment"], "output": CASES["G04"]["annotation"]}
    with pytest.raises(ValueError, match="test families"):
        llm_run.run(TEXTS, Fake(), tmp_path / "responses.jsonl", "some-model", examples=[example], test_clusters={"77"})


def test_the_request_carries_the_output_format_and_waits_when_the_api_is_busy(monkeypatch):
    """The request has the model, the output format and the key, a 429 is waited out once, and the token counts add up."""
    sent, naps = [], []

    def urlopen(request, timeout):
        """Fail with 429 on the first call, then answer with an empty JSON reply and token counts."""
        sent.append(request)
        if len(sent) == 1:
            raise llm_run.urllib.error.HTTPError(request.full_url, 429, "busy", {}, io.BytesIO())
        reply = {"choices": [{"message": {"content": "{}"}}], "model": "some-model-dated",
                 "usage": {"prompt_tokens": 7, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 5}}}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(llm_run.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(llm_run.time, "sleep", naps.append)
    complete = llm_run.openai_client("some-model", url="http://localhost/v1/chat/completions")
    assert complete([{"role": "user", "content": "hi"}]) == "{}"
    body = json.loads(sent[-1].data)
    assert body == {"model": "some-model", "response_format": RESPONSE_FORMAT, "messages": [{"role": "user", "content": "hi"}]}
    assert sent[-1].get_header("Authorization") == "Bearer test-key" and naps == [2]
    assert dict(complete.usage) == {"prompt_tokens": 7, "completion_tokens": 2, "prompt_tokens_details.cached_tokens": 5}
    assert dict(complete.served) == {"some-model-dated": 1}  # the name the API answered with


def test_the_run_record_adds_up_over_a_resumed_run_and_a_cached_rerun_leaves_it(tmp_path):
    """The record keeps the model, prompt and counts. A second run with new answers adds its tokens, answers and
    date. A rerun that asked for nothing new changes nothing, and another prompt starts the record over."""
    path = tmp_path / "run.json"
    facts = {"model": "m", "prompt_id": "abc", "dates": ["2026-01-01"], "texts": 3}
    llm_run.write_run_record(path, facts, {"m-dated": 2}, {"prompt_tokens": 10})
    llm_run.write_run_record(path, {**facts, "dates": ["2026-01-02"]}, {"m-dated": 1}, {"prompt_tokens": 4})
    llm_run.write_run_record(path, {**facts, "dates": ["2026-01-03"]}, {}, {})
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["answered_by"] == {"m-dated": 3} and saved["tokens"] == {"prompt_tokens": 14}
    assert saved["dates"] == ["2026-01-01", "2026-01-02"] and saved["texts"] == 3
    llm_run.write_run_record(path, {**facts, "prompt_id": "xyz", "dates": ["2026-01-04"]}, {"m-dated": 1}, {"prompt_tokens": 1})
    assert json.loads(path.read_text(encoding="utf-8"))["tokens"] == {"prompt_tokens": 1}


def test_another_model_is_a_name_an_address_and_the_variable_with_its_key(monkeypatch):
    """Another model, address and key variable go into the request, and a missing default key stops the run."""
    sent = []

    def urlopen(request, timeout):
        """Record the request and answer with an empty JSON reply."""
        sent.append(request)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OTHER_KEY", "other-key")
    monkeypatch.setattr(llm_run.urllib.request, "urlopen", urlopen)
    address = "http://localhost:11434/v1/chat/completions"
    complete = llm_run.openai_client("other-model", url=address, key_env="OTHER_KEY")
    assert complete([{"role": "user", "content": "hi"}]) == "{}"
    assert sent[0].full_url == address and sent[0].get_header("Authorization") == "Bearer other-key"
    assert json.loads(sent[0].data)["model"] == "other-model"
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        llm_run.openai_client("some-model")  # no key set for the default variable
