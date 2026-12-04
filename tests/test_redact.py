import copy
import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from atf_comments import llm_run
from atf_comments import redact as redaction
from atf_comments.llm_prompt import build_messages
from atf_comments.redact import check_rows, redact, redactions

CASES = {f["id"]: f for f in json.loads((Path(__file__).parent / "fixtures" / "codebook_v1.0_fixtures.json")
                                        .read_text(encoding="utf-8"))["fixtures"]}
N, A, P, E, U = "[REDACTED_NAME]", "[REDACTED_ADDRESS]", "[REDACTED_PHONE]", "[REDACTED_EMAIL]", "[REDACTED_URL]"

# Every name, address and number here is made up. Each pair is (comment text, what redact() should give).
CONTACTS = [
    ("Write me at jane.doe@example.com today.", f"Write me at {E} today."),
    ("Call (555) 123-4567 or 555-123-4567 or 555.123.4567.", f"Call {P} or {P} or {P}."),
    ("Read https://www.example.org/report.pdf. Then see www.example.com/page", f"Read {U}. Then see {U}"),
    ("Mail it to 12 Main St, Suite 4, Springfield, IL 62701 please.", f"Mail it to {A} please."),
    ("Our office is at 1200 N 9th Ave, Cedar Falls, SD 57000.", f"Our office is at {A}."),
    ("Send mail to P.O. Box 12, Reno, NV 89501 instead.", f"Send mail to {A} instead."),
    ("Doe Mercantile Reno, NV 89501", f"Doe Mercantile {A}"),
    ("Reach us: 555-123-4567 doeguns.com", f"Reach us: {P} {U}"),
]
KEPT = [
    "See 144 S. Ct. 1889, 164 Ohio St. 3d 291, 91 FR 25216 and 18 U.S.C. 922(c).",
    "Sites like GunBroker.com and atf.gov already list this.",
    "Bureau of Alcohol, Tobacco, Firearms and Explosives 99 New York Ave. NE Washington, DC 20226 Dear Director:",
    "Jane Doe said it best when she testified. I agree with the 2008 Supreme Court ruling.",
    "I live in Albany, New York",
    "Good rule. God Bless America",
    "I recommend adopting the proposed rule change. Thank You",
    "I am Native American, and I hunt.",
    "My name is [NAME], and I am writing to OPPOSE this rule.",
    "Respectfully submitted, Rusted Helix Armory LLC",
    "This comment is submitted by ShopAGear Digital Holdings Inc., a licensed dealer.",
]
NAMES = [
    ("My name is Jane Doe, and I oppose this. Thank you. Jane Doe", f"My name is {N}, and I oppose this. Thank you. {N}"),
    ("My name is Dana, and I oppose this.", f"My name is {N}, and I oppose this."),
    ("My name is Karen Example I am writing to oppose this.", f"My name is {N} I am writing to oppose this."),
    ("My name is Vin sample, and I oppose this.", f"My name is {N}, and I oppose this."),
    ("I am Jane Doe, and I oppose this rule.", f"I am {N}, and I oppose this rule."),
    ("I oppose this. Sincerely, Jane Doe", f"I oppose this. Sincerely, {N}"),
    ("I oppose this. Sincerely, Jane D.", f"I oppose this. Sincerely, {N}"),
    ("Please withdraw it. Regards, Pat Q. Example", f"Please withdraw it. Regards, {N}"),
    ("This rule is bad. Mary Ann Sample", f"This rule is bad. {N}"),
    ("This rule is bad. -Jane Doe", f"This rule is bad. -{N}"),
    ("Thank you, An outraged citizen, Jane Q.Doe", f"Thank you, An outraged citizen, {N}"),
    ("Sincerely, /s/ Jon E. Sample ____ Jon E. Sample President Sample Action",
     f"Sincerely, /s/ {N} ____ {N} President Sample Action"),
    ("Do not pass it. Rex Example Cell: 210-555-1668", f"Do not pass it. {N} Cell: {P}"),
    ("Letter. Stan and Sue Sample 203 Elm St. Anytown, TX 75000 and more follows here.",
     f"Letter. {N} and {N} {A} and more follows here."),
    ("Sincerely, Ann Sample, Ohio Bob Example, Texas Rev. Cy Doe, New Mexico",
     f"Sincerely, {N}, Ohio {N}, Texas Rev. {N}, New Mexico"),
    ("Sincerely, Ann Sample Director Sample Fund Bob Example Senior Counsel Sample Fund",
     f"Sincerely, {N} Director Sample Fund {N} Senior Counsel Sample Fund"),
]
CREDENTIALS = [
    ("I oppose this rule. Thank you, Pat Q. Example, RN", f"I oppose this rule. Thank you, {N}, RN"),
    ("Sincerely, Dr Dana Sample Clinical Counselor Former School Nurse",
     f"Sincerely, Dr {N} Clinical Counselor Former School Nurse"),
    ("Respectfully submitted, Sam Sample Owner Sample Guns LLC", f"Respectfully submitted, {N} Owner Sample Guns LLC"),
    ("Thank you for your time. Dana Sample, Owner, The Sample Boutique in Hartford, Connecticut.",
     f"Thank you for your time. {N}, Owner, The Sample Boutique in Hartford, Connecticut."),
    ("Respectfully, Stan Sample Type 07 Federal Firearms Licensee", f"Respectfully, {N} Type 07 Federal Firearms Licensee"),
    ("Sincerely, Rev. J Robin Sample Anytown Ohio", f"Sincerely, Rev. {N} Anytown Ohio"),
]


@pytest.mark.parametrize("text, want", CONTACTS)
def test_contact_details_are_replaced_anywhere_in_the_text(text, want):
    """Emails, phone numbers, web addresses, street addresses and a site name next to a contact detail become placeholders."""
    assert redact(text) == want


@pytest.mark.parametrize("text", KEPT)
def test_citations_site_names_the_agency_address_and_names_in_the_argument_are_kept(text):
    """Legal citations, sites the comment talks about, the agency's own address, capitalised phrases, an identity after
    "I am", an unfilled template name and business names all pass through unchanged."""
    assert redactions(text) == (text, [])


@pytest.mark.parametrize("text, want", NAMES)
def test_names_are_replaced_where_a_person_signs_or_introduces_themselves(text, want):
    """A name after an introduction or a sign-off, at the end of a comment, before a contact detail, and co-signers."""
    assert redact(text) == want


@pytest.mark.parametrize("text, want", CREDENTIALS)
def test_credentials_titles_and_business_names_stay_next_to_the_placeholder(text, want):
    """What discloses a role (a credential, a job title, a business name, a licence type) is still there with the name gone."""
    assert redact(text) == want


def test_a_second_run_changes_nothing():
    """Redacting redacted text gives the same text, so a comment can pass through redact() twice."""
    for text, _ in CONTACTS + NAMES + CREDENTIALS:
        once = redact(text)
        assert redactions(once) == (once, [])


def test_redactions_lists_what_was_removed_by_kind():
    """The second value names each thing that was taken out and its kind."""
    clean, found = redactions("Sincerely, Jane Doe 12 Main St, Springfield, IL 62701 555-123-4567 jane@example.com")
    assert clean == f"Sincerely, {N} {A} {P} {E}"
    assert sorted(found) == [("ADDRESS", "12 Main St, Springfield, IL 62701"), ("EMAIL", "jane@example.com"),
                             ("NAME", "Jane Doe"), ("PHONE", "555-123-4567")]


def test_messages_carry_the_redacted_comment_and_examples():
    """build_messages redacts the comment and every example text, so nothing is put in a message as it was written."""
    ex = {"cluster": "7", "text": "I support this. Sincerely, Bob Example bob@example.com", "output": CASES["G04"]["annotation"]}
    msgs = build_messages("I oppose this. Sincerely, Jane Doe, RN 555-123-4567", examples=[ex])
    sent = " ".join(m["content"] for m in msgs[1:])
    assert f"Sincerely, {N}, RN {P}" in msgs[-1]["content"] and f"Sincerely, {N} {E}" in msgs[1]["content"]
    assert not any(raw in sent for raw in ("Jane Doe", "555-123-4567", "Bob Example", "bob@example.com"))


def signed_case():
    """The G01 codebook example with a made-up signature added, and an annotation that quotes the redacted signature."""
    text = CASES["G01"]["comment"] + " Sincerely, Jane Doe, RN 555-123-4567 jane@example.com"
    out = copy.deepcopy(CASES["G01"]["annotation"])
    out["professional_roles"] = [*out["professional_roles"], "health_crisis_professional"]
    out["roles_evidence"] += f' || [health_crisis_professional]: "{N}, RN"'
    return text, out


def test_the_model_sees_redacted_text_and_its_quotes_are_checked_against_that_text(tmp_path):
    """The request has placeholders, not the signature. A placeholder quote passes; a quote of the removed name is flagged."""
    text, out = signed_case()
    texts, sent = pd.DataFrame({"comment_id": ["c1"], "text": [text]}), []

    def complete(messages):
        """Keep the request and answer with the annotation."""
        sent.append(messages[-1]["content"])
        return json.dumps(out)

    rows, unread = llm_run.run(texts, complete, tmp_path / "a.jsonl", "some-model")
    assert unread == [] and rows[0]["problems"] == ""
    assert f"{N}, RN {P} {E}" in sent[0] and "Jane Doe" not in sent[0] and "555-123-4567" not in sent[0]
    assert CASES["G01"]["comment"] in sent[0]  # the rest of the comment is untouched
    out["roles_evidence"] = out["roles_evidence"].replace(N, "Jane Doe")
    rows, _ = llm_run.run(texts, complete, tmp_path / "b.jsonl", "some-model")
    assert "not in the comment word for word" in rows[0]["problems"]


def test_a_cached_response_is_reused_only_for_the_same_redacted_text(tmp_path, monkeypatch):
    """A rerun reads the cache, a change in what redaction gives asks the model again, and the cache line has the text's hash."""
    text, out = signed_case()
    texts, calls, cache = pd.DataFrame({"comment_id": ["c1"], "text": [text]}), [], tmp_path / "responses.jsonl"

    def complete(messages):
        """Count the request and answer with the annotation."""
        calls.append(messages[-1]["content"])
        return json.dumps(out)

    llm_run.run(texts, complete, cache, "some-model")
    llm_run.run(texts, complete, cache, "some-model")
    assert len(calls) == 1
    line = json.loads(cache.read_text(encoding="utf-8").splitlines()[0])
    assert line["sent"] == llm_run.sent_id(redact(text)) and set(line) == {"comment_id", "sent", "raw"}
    monkeypatch.setattr(llm_run, "redact", lambda t: redact(t).replace(P, "[REDACTED_PHONE] "))
    llm_run.run(texts, complete, cache, "some-model")
    assert len(calls) == 2  # the text that would be sent changed, so the old response is not reused


def test_check_rows_mix_texts_that_changed_with_texts_that_did_not():
    """Half of the picked rows had something removed, the other half had nothing removed, and the counts are by kind."""
    changed = [f"Comment {i}. Sincerely, Jane Doe jane{i}@example.com" for i in range(5)]
    same = [f"Comment {i} with nothing to remove." for i in range(5)]
    texts = pd.DataFrame({"comment_id": [f"c{i}" for i in range(10)], "text": changed + same})
    rows, picked, kinds = check_rows(texts, sample=4, seed=1)
    assert len(rows) == 10 and len(picked) == 4 and dict(kinds) == {"NAME": 5, "EMAIL": 5}
    assert sum(r["removed_count"] > 0 for r in picked) == 2
    row = next(r for r in picked if r["removed_count"])
    assert row["removed"].startswith("EMAIL: jane") and "NAME: Jane Doe" in row["removed"] and N in row["redacted_text"]
    assert len(check_rows(texts.head(3), sample=4)[1]) == 3  # fewer texts than asked for gives them all


def test_the_command_writes_a_check_file_outside_the_sheets_folder(tmp_path):
    """The command reads the sampled texts of one split and writes the check file, and refuses the labeling sheets folder."""
    sheets = tmp_path / "sheets"
    sheets.mkdir()
    rows = [{"comment_id": "d1", "cluster": "1", "split": "dev", "pilot": "no", "text": "Bad rule. Sincerely, Jane Doe"},
            {"comment_id": "d2", "cluster": "2", "split": "dev", "pilot": "no", "text": "Good rule."},
            {"comment_id": "t1", "cluster": "3", "split": "test", "pilot": "no", "text": "Call 555-123-4567."}]
    with open(sheets / "assignments.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["comment_id", "cluster", "split", "pilot"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(tmp_path / "frozen.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"submission_ids": [r["comment_id"]], "record_status": "ready", "text": r["text"]}) + "\n")
    paths = ["--assignments", str(sheets / "assignments.csv"), "--frozen", str(tmp_path / "frozen.jsonl")]
    redaction.main(["--split", "dev", "--out", str(tmp_path / "out"), *paths])
    check = pd.read_csv(tmp_path / "out" / "redaction_check_dev.csv")
    assert list(check["comment_id"]) == ["d1", "d2"] and list(check["removed_count"]) == [1, 0]
    assert check.loc[0, "redacted_text"] == f"Bad rule. Sincerely, {N}" and check.loc[0, "removed"] == "NAME: Jane Doe"
    (sheets / "labeler_a_main.csv").write_text("comment_id\n", encoding="utf-8")
    with pytest.raises(ValueError, match="labeling sheets"):
        redaction.main(["--out", str(sheets), *paths])
