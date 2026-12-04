"""The LLM classifier's prompt, its JSON output format, and the parser that turns a response
into a prediction row the scoring script can read.

The system prompt is the team's zero-shot prompt (prompts/ATF-2026-0266_ZeroShot_Prompt_v1.0_Master.txt,
specification 1.0-flat-2026-11-21), read word for word. The model returns the codebook's 8 fields,
and every response is checked with validate.py, so made-up quotes and missing notes are counted
instead of silently kept. Few-shot examples can be added after the pilot review; they never
come from test families. Comment texts are redacted (redact.py) as they are put into a message.

    python -m atf_comments.llm_prompt      prints the system prompt
"""
import json
from pathlib import Path

from .labels import ARGUMENTS, BUCKETS, FIELDS, MULTI, NONE_DISCLOSED, SPEC, STANCES
from .redact import redact
from .validate import row_from_record, validate

PROMPT_FILE = Path(__file__).parent / "prompts" / "ATF-2026-0266_ZeroShot_Prompt_v1.0_Master.txt"
SYSTEM_PROMPT = PROMPT_FILE.read_text(encoding="utf-8").strip()
PROMPT_VERSION = SPEC

USER_TEMPLATE = 'Comment:\n"""\n{text}\n"""'


def _label_list(labels):
    """A JSON-schema array of strings limited to the given labels."""
    return {"type": "array", "items": {"type": "string", "enum": labels}}


# For the OpenAI chat completions API: response_format=RESPONSE_FORMAT
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "comment_annotation",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "stance": {"type": "string", "enum": STANCES},
                "arguments": _label_list(ARGUMENTS),
                "arguments_evidence": {"type": "string"},
                **{field: _label_list(labels + [NONE_DISCLOSED]) for field, labels in BUCKETS.items()},
                "roles_evidence": {"type": "string"},
                "notes": {"type": "string"},
            },
            "required": FIELDS,
            "additionalProperties": False,
        },
    },
}

# Filled in after the pilot review, if few-shot is used. Each example: {"cluster", "text", "output"},
# where output is an annotation with the 8 fields.
EXAMPLES = []


def build_messages(text, examples=None, test_clusters=()):
    """Chat messages for one comment: the system prompt, any few-shot examples as
    user/assistant turns, then the comment.

    Every comment text goes through redact() here, so no message carries contact details. Check a
    response against redact(text), which is the text the model saw."""
    examples = EXAMPLES if examples is None else examples
    leaked = [ex["cluster"] for ex in examples if str(ex["cluster"]) in {str(c) for c in test_clusters}]
    if leaked:
        raise ValueError(f"few-shot examples come from test families: {leaked}")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples:
        messages.append({"role": "user", "content": USER_TEMPLATE.format(text=redact(ex["text"]))})
        messages.append({"role": "assistant", "content": json.dumps(ex["output"], ensure_ascii=False)})
    messages.append({"role": "user", "content": USER_TEMPLATE.format(text=redact(text))})
    return messages


def parse_response(raw, text):
    """Read one JSON response and check it against the codebook and the comment text.

    Returns {"record": the 8 fields, "problems": validate() messages}. Raises ValueError when it cannot be
    scored (not JSON, missing fields, a label outside the lists); quote and note problems are returned instead."""
    out = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(out, dict) or set(out) != set(FIELDS):
        raise ValueError(f"response does not have the 8 fields: {sorted(out) if isinstance(out, dict) else type(out)}")
    if out["stance"] not in STANCES:
        raise ValueError(f"bad stance in response: {out['stance']!r}")
    for field, labels in MULTI.items():
        allowed = labels if field == "arguments" else labels + [NONE_DISCLOSED]
        bad = [v for v in out[field] if v not in allowed] if isinstance(out[field], list) else [out[field]]
        if bad:
            raise ValueError(f"bad {field} labels in response: {bad}")
    record = {f: out[f] for f in FIELDS}
    return {"record": record, "problems": validate(record, text)}


def to_prediction_row(comment_id, parsed, model):
    """One row of the predictions file, with the same 8 columns as the labeling sheets."""
    return {"comment_id": comment_id, **row_from_record(parsed["record"]), "model": model,
            "prompt_version": PROMPT_VERSION, "problems": " | ".join(parsed["problems"])}


if __name__ == "__main__":
    print(SYSTEM_PROMPT)
