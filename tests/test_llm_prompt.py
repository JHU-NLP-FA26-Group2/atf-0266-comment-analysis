import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from atf_comments.labels import ARGUMENTS, BUCKETS, FIELDS, MULTI, NONE_DISCLOSED, SPEC, STANCES, load_labels
from atf_comments.llm_prompt import (RESPONSE_FORMAT, SYSTEM_PROMPT, build_messages, parse_response,
                                     to_prediction_row)

CASES = {f["id"]: f for f in json.loads((Path(__file__).parent / "fixtures" / "codebook_v1.0_fixtures.json")
                                        .read_text(encoding="utf-8"))["fixtures"]}


def test_prompt_is_the_team_prompt_and_names_every_label():
    """The prompt starts with SYSTEM PROMPT, names the specification, and quotes every label and field name."""
    assert SYSTEM_PROMPT.startswith("SYSTEM PROMPT")
    assert f"SPECIFICATION: {SPEC}" in SYSTEM_PROMPT
    for lab in STANCES + [lab for labels in MULTI.values() for lab in labels] + [NONE_DISCLOSED]:
        assert f'"{lab}"' in SYSTEM_PROMPT, lab
    for field in FIELDS:
        assert f'"{field}"' in SYSTEM_PROMPT


def test_schema_allows_only_the_label_lists():
    """The schema requires all 8 fields; stance, arguments and each role bucket accept only their codebook labels."""
    schema = RESPONSE_FORMAT["json_schema"]["schema"]
    assert schema["required"] == FIELDS and set(schema["properties"]) == set(FIELDS)
    assert schema["properties"]["stance"]["enum"] == STANCES
    assert schema["properties"]["arguments"]["items"]["enum"] == ARGUMENTS
    for field, labels in BUCKETS.items():
        assert schema["properties"][field]["items"]["enum"] == labels + [NONE_DISCLOSED]


def test_messages_and_test_family_guard():
    """The request has system, example and user messages, and refuses an example from a test family."""
    ex = {"cluster": "77", "text": CASES["G04"]["comment"], "output": CASES["G04"]["annotation"]}
    msgs = build_messages(CASES["G01"]["comment"], examples=[ex])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert CASES["G01"]["comment"] in msgs[-1]["content"]
    assert json.loads(msgs[2]["content"]) == CASES["G04"]["annotation"]
    with pytest.raises(ValueError, match="test families"):
        build_messages("text", examples=[ex], test_clusters={77})


def test_a_correct_response_has_no_problems_and_reads_back_like_a_sheet(tmp_path):
    """The G01 fixture parses with no problems, and its prediction row reads back as oppose, a dealer and the prompt version."""
    p = parse_response(json.dumps(CASES["G01"]["annotation"]), CASES["G01"]["comment"])
    assert p["problems"] == []
    path = tmp_path / "pred.csv"
    pd.DataFrame([to_prediction_row("c1", p, "model-x")]).to_csv(path, index=False)
    df = load_labels(path)
    assert df.loc[0, "stance"] == "oppose"
    assert df.loc[0, "arguments"] == {"screening", "safety"}
    assert df.loc[0, "role_group"] == "dealer"
    assert df.loc[0, "prompt_version"] == SPEC


def test_a_made_up_quote_is_flagged_but_the_labels_are_kept():
    """A quote that is not in the comment is flagged, and the labels are kept."""
    out = copy.deepcopy(CASES["G01"]["annotation"])
    out["roles_evidence"] = '[dealer]: "I have run a gun store for 20 years"'
    p = parse_response(out, CASES["G01"]["comment"])
    assert p["record"]["professional_roles"] == ["dealer"]
    assert any("not in the comment word for word" in x for x in p["problems"])


@pytest.mark.parametrize("change, match", [
    ({"stance": "neutral"}, "bad stance"),
    ({"arguments": ["identity fraud"]}, "bad arguments labels"),
    ({"roles": ["dealer"]}, "8 fields"),
])
def test_unscorable_responses_raise(change, match):
    """A response that cannot be scored raises an error."""
    out = {**CASES["G01"]["annotation"], **change}
    with pytest.raises(ValueError, match=match):
        parse_response(out, CASES["G01"]["comment"])
