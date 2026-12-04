"""Take contact details out of a comment before it is sent to a model.

Emails, phone numbers, web addresses and street addresses are replaced anywhere in the text.
Names are replaced only where a person signs or introduces themselves: after "My name is" or
"I am", after a sign-off such as "Sincerely," or "/s/", at the very end of a comment, right
before a contact detail, and where co-signers are listed. Names inside the argument are left,
and so are credentials, job titles and business names, since they can be the only place a role
is disclosed. The frozen texts are stored as one line, so a signature is found by its wording,
not by line breaks.

The placeholders are the ones the prompt explains: [REDACTED_NAME], [REDACTED_ADDRESS],
[REDACTED_PHONE], [REDACTED_EMAIL] and [REDACTED_URL]. redact() gives the same result when it
is run on its own output. Names are found by rules, so some are missed; the check file is for
a person to read before anything is sent.

    python -m atf_comments.redact --split dev --sample 30      writes a file for a spot check
"""
import argparse
import csv
import logging
import random
import re
from collections import Counter

from . import dataset

log = logging.getLogger(__name__)

KINDS = ("NAME", "ADDRESS", "PHONE", "EMAIL", "URL")
PLACEHOLDER = {kind: f"[REDACTED_{kind}]" for kind in KINDS}
_CONTACT = r"\[REDACTED_(?:ADDRESS|PHONE|EMAIL|URL)\]"
_NAMED = PLACEHOLDER["NAME"]

_STATE = (r"(?:A[LKZR]|C[AOT]|D[CE]|FL|GA|HI|I[ADLN]|K[SY]|LA|M[ADEINOST]|N[CDEHJMVY]|O[HKR]|PA|RI|S[CD]|T[NX]|UT|V[AT]"
          r"|W[AIVY])")
STATE_NAMES = ("Alabama Alaska Arizona Arkansas California Colorado Connecticut Delaware Florida Georgia Hawaii Idaho "
               "Illinois Indiana Iowa Kansas Kentucky Louisiana Maine Maryland Massachusetts Michigan Minnesota "
               "Mississippi Missouri Montana Nebraska Nevada Ohio Oklahoma Oregon Pennsylvania Tennessee Texas Utah "
               "Vermont Virginia Washington Wisconsin Wyoming").split()
_STATE_NAME = (r"(?:" + "|".join(STATE_NAMES) + r"|New (?:Hampshire|Jersey|Mexico|York)|(?:North|South) (?:Carolina|Dakota)"
               r"|Rhode Island|West Virginia|D\.C\.)")

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
URL = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"“”]+?(?=[.,;:!?)\]'’”\"]*(?:\s|$))")
PHONE = re.compile(r"(?<![\w-])(?:\+?1[\s.-]?)?(?:\(?\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\d-])")

_CITY_WORD = r"[A-Z][A-Za-z.'’-]+"
_CITY_STATE_ZIP = rf"{_CITY_WORD},?\s+(?:{_STATE}|{_STATE_NAME}),?\s+\d{{5}}(?:-\d{{4}})?(?!\d)"
_AFTER_STREET = rf"(?:\s*[,•|]?\s*(?:[A-Z][A-Za-z.'’-]+\s+){{0,2}}{_CITY_STATE_ZIP})?"
_ROAD = (r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Highway|Hwy|Place|Pl|Circle|Parkway|Pkwy"
         r"|Trail|Terrace)")
_QUADRANT = r"(?:,?\s*(?:N\.?E|N\.?W|S\.?E|S\.?W)\b\.?)?"
_UNIT = r"(?:,?\s*(?:Suite|Ste\.?|Apt\.?|Unit|Floor|Mail\s?[Ss]top|#)\s*[\w.-]*\w)?"
ADDRESS = re.compile(
    rf"\b\d{{1,6}}\s+(?:[NSEW]\.?\s+)?(?:(?:[A-Z][A-Za-z'’-]*|\d+(?:st|nd|rd|th))\s+){{1,4}}?{_ROAD}\b(?!\.?\s*\d[dD]\b)\.?"
    rf"{_QUADRANT}{_UNIT}{_QUADRANT}{_AFTER_STREET}"                 # 12 Main St, Suite 4, Springfield, IL 62701
    rf"|\bP\.?\s?O\.?\s*Box\s+\d+{_AFTER_STREET}"                    # P.O. Box 12, Springfield, IL 62701
    rf"|(?<![A-Za-z])(?P<before>[A-Z][A-Za-z.'’-]+\s+)?(?P<city>[A-Z][A-Za-z.'’-]+){_CITY_STATE_ZIP[len(_CITY_WORD):]}")
# The agency's own mailing addresses open most letters and are nobody's contact details.
AGENCY = re.compile(r"\b20226\b|\b20530\b|\b99 New York Ave")
# With no street in front, the word before a city belongs to it only in a two-word city: San Antonio, Cedar Falls.
CITY_FIRST = set("san los las new fort saint st. santa el la port mount mt. north south east west lake grand little baton des "
                 "sioux cedar palm long corpus ann twin".split())
CITY_SECOND = set("falls city springs beach hills heights park center branch arbor rapids rock valley lake island harbor grove "
                  "creek bay bluff fork forks junction point ridge station township village vista".split())
_DOMAIN = r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|net|gov|edu|us|info|biz|io|co)\b(?:/[^\s<>\"“”]*[\w/])?"
DOMAIN_BEFORE = re.compile(rf"{_DOMAIN}(?=\s+{_CONTACT})")        # a bare site name next to a contact detail
DOMAIN_AFTER = re.compile(rf"(?<=(?:DDRESS|_PHONE|_EMAIL|ED_URL)\]\s){_DOMAIN}")

_WORD = r"(?:[A-Z][a-z][A-Za-z'’-]*|[A-Z]['’][A-Z][a-z]+)"    # Jane, McKelvie, O'Brien, Castelli-Hill
_SHORT = r"(?:Wm|Chas|Jos|Geo|Thos|Jas|Robt|Benj)\."
# First and last word, with an initial allowed in front or in between: Jane Doe, Jane Q. Doe, J. Quincy Doe, Wm. Doe
NAME = re.compile(rf"(?<![A-Za-z'’])(?<![A-Za-z'’]-)(?:{_SHORT}|(?:(?:[A-Z]\.|[B-HJ-Z])\s+)?{_WORD})"
                  rf"(?:\s+[A-Z]\.?\s*|\s+){_WORD}(?![A-Za-z'’-])")
_ONE = re.compile(rf"{_WORD}(?![A-Za-z'’-])")
_THIRD = re.compile(rf"\s+({_WORD})(?![A-Za-z'’-])")
_JUNIOR = re.compile(r",?\s+(?:Jr|Sr|II|III|IV)\b\.?")
_INITIAL = re.compile(r"(?<![A-Za-z'’])[A-Z]\.?(?![a-z'’])")
_NEXT_WORD = re.compile(r"\s+([A-Za-z][A-Za-z'’-]*)")
_LOWER_SURNAME = re.compile(rf"{_WORD}\s+[a-z][a-z'’-]+(?=\s*[,.])")
TITLES = ("Mr Mrs Ms Miss Mx Dr Rev Hon Sgt Lt Capt Col Maj Gen Cpl Pvt Prof Sen Rep Fr Gov Det Cmdr Adm Pastor Rabbi Sheriff "
          "Chief Officer Deputy Judge Senator Representative Professor Reverend Doctor Attorney Mayor Governor Congressman "
          "Congresswoman Councilman Councilwoman Councilmember Commissioner Delegate Supervisor Detective Trooper Marshal "
          "Commander Admiral Major Colonel Captain Lieutenant Sergeant Corporal").split()
_TITLE = r"(?:(?:" + "|".join(TITLES) + r")\b\.?\s+){0,2}"    # kept in front of the placeholder
_STRONG = (r"sincerely(?: yours)?|respectfully(?: submitted(?: by)?| yours)?|very respectfully|(?:best |kind |warm )?regards"
           r"|yours truly|very truly yours|cordially|signed|submitted by|v/r")
INTRO = re.compile(rf"(?i:\bmy name is)\s+{_TITLE}")
SIGN_OFF = re.compile(rf"(?:(?i:\b(?:{_STRONG}))\s*[,:;.]?\s*(?:/s/\s*)?|/s/\s*)(?:_+\s*)?{_TITLE}")
I_AM = re.compile(rf"\bI am\s+{_TITLE}")               # "I am Jane Doe, and I oppose"
_ODD_INTRO = re.compile(r"\[?[A-Za-z][A-Za-z.'’-]*(?:\s+[A-Za-z][A-Za-z.'’-]*){0,2}(?=\s*,)")   # "My name is [jane. Doe ,"
SIGNATURE_LINE = re.compile(rf"_{{4,}}\s*{_TITLE}")    # a name typed under a signature line
# A co-signer: a name followed by a job title, in a block of names and titles after another signer.
TITLED = re.compile(r"\s*,?\s+(?:(?:Senior|Executive|Vice|Deputy|Assistant|Managing|General|Legal|Chief|Staff|United States"
                    r"|Ranking)\s+)*(?:Director|President|Counsel|Attorney|Owner|Founder|Co-Founder|Manager|Member|Chair"
                    r"|Chairman|Chairwoman|Partner|Secretary|Treasurer|Officer|Senator|Representative)\b")
SIGNER_ZONE = 300
_TWO_LOWER = re.compile(r"(?:\b[a-z]+\b[^A-Za-z\[]*){2}")
_FIRST_AND_INITIAL = re.compile(rf"({_WORD})(?:\s+[A-Z]\.)?(?=[\s.]*$)")
BEFORE_CONTACT = re.compile(r"\s*,?\s+(?:(?:Cell|Phone|Tel|Mobile|Fax|E-?mail)\b\.?\s*:?\s*)?"
                            r"\[REDACTED_(?:ADDRESS|PHONE|EMAIL)\]")
# What may sit right before a name that ends the comment: a sign-off or thanks, or in a short comment the end of a
# sentence or a dash. Long letters end in footnotes, where a headline looks like a name.
AFTER_THANKS = re.compile(rf"(?i:\b(?:{_STRONG}|thank you|thanks|best))\b[^.!?]{{0,60}}?[,:;]?\s+{_TITLE}$")
AFTER_SENTENCE = re.compile(rf"(?:[.!?][\"”’)\]]*\s+|[-–—~•|]\s*){_TITLE}$")
SHORT_COMMENT = 6000
AND_AFTER = re.compile(rf"{re.escape(_NAMED)},?\s+(?:and|&)\s+{_TITLE}")
NEXT_SIGNER = re.compile(rf"{re.escape(_NAMED)},?\s+(?:{_STATE}\b|{_STATE_NAME}),?\s+{_TITLE}")   # "[name], Ohio Jane Doe, Texas"
AND_BEFORE = re.compile(rf"(?<![A-Za-z'’-])({_WORD})(?=\s+(?:and|&)\s+{re.escape(_NAMED)})")
_PROSE = re.compile(r"(?:\b[a-z]+\b[^A-Za-z\[]*){3}")
SIGNATURE_ZONE = 260    # a name that ends the comment starts within this many characters of the end
SIGNATURE_TAIL = 200    # and at most this much may follow it

# Capitalised words that are not part of a person's name.
NOT_NAMES = set("""
a all also am an and any as at attn be best bless but dear do for from god i if in it me my no not of on or our please re
regards respectfully see shall sincerely stop thank thanks that the these this to truly vote we with yes you your yours
act america american americans amendment atf bureau comment comments congress constitution constitutional control court
department docket enforcement federal firearm firearms government gun guns infringed justice law national new proposed
public register rule safety second state states supreme united
attorney business chair chairman chief citizen collector concerned constituent counsel customer dealer director doctor
executive founder general instructor legal licensee manager member mother father nurse officer owner parent partner pastor
physician president resident retired senior sheriff shooter taxpayer teacher type veteran vice voter grandmother grandfather
alliance armory arms association center city club co coalition college company corp county enterprises foundation group inc
institute llc mercantile outdoors pawn range school shooting shop sports store supply tactical town university
cell email fax mobile phone tel website
committee democratic house members page ranking republican senate
monday tuesday wednesday thursday friday saturday sunday
""".split()) | {t.lower() for t in TITLES} | {s.lower() for s in STATE_NAMES} - {"virginia", "georgia", "washington", "montana"}
# After "I am", a capitalised pair with one of these is who the author is, not what they are called.
IDENTITY = set("african again air alaska alaskan army asian black board born catholic certified christian coast corps cuban "
               "force gold guard hawaiian heart hispanic indian islander jewish latina latino licensed marine mexican muslim "
               "native navy pacific puerto purple registered rican spirit star two white".split())
# A capitalised pair followed by one of these is a business name, not a person.
BUSINESS = set("armory arms arsenal co company corp enterprises guns gunworks holdings inc industries international llc "
               "manufacturing mercantile outdoors outfitters outpost pawn supply".split())


def _is_name_word(word):
    """True when a capitalised word can be part of a person's name. A word with two capitals inside is a brand."""
    bare = word.lower().rstrip(".")
    return (bare not in NOT_NAMES and bare not in BUSINESS and not bare.endswith(("'s", "’s"))
            and sum(c.isupper() for c in word[1:]) <= 1)


def _name_end(text, m, scanning=False):
    """Where the person's name matched by m ends, or None when the match is not a person's name.

    A third word is taken when the name has no initial and no other capitalised word follows it, so
    "Mary Ann Sample" is one name while "Jane Doe Owner Doe Guns" stops after "Jane Doe". A job title
    may follow the third word too, unless the match came from scanning the text, where its first word
    could be the end of an organisation's name."""
    if not all(_is_name_word(w) for w in re.findall(r"[A-Za-z'’-]{2,}\.?", m.group(0))):
        return None
    end = m.end()
    if not _INITIAL.search(m.group(0)):
        third = _THIRD.match(text, end)
        if third and _is_name_word(third.group(1)) and third.group(1) not in STATE_NAMES:
            capital_next = re.match(r"\s+[A-Z]", text[third.end():third.end() + 4])
            if not capital_next or (not scanning and TITLED.match(text, third.end())):
                end = third.end()
    junior = _JUNIOR.match(text, end)
    if junior:
        end = junior.end()
    following = _NEXT_WORD.match(text, end)
    if following and following.group(1).lower() in BUSINESS:
        return None
    return end


def _signature_follows(text, end):
    """True when what follows a name looks like the rest of a signature, not the rest of a sentence."""
    tail = text[end:]
    return len(tail) <= SIGNATURE_TAIL and not re.match(r"\s+[a-z]", tail) and not _PROSE.search(tail)


def _name_spans(text):
    """(start, end) of each name to replace: after an introduction or a sign-off, and right before a contact detail."""
    spans = []
    for m in INTRO.finditer(text):
        at = m.end()
        name = NAME.match(text, at)
        end = _name_end(text, name) if name else None
        if end is None:
            alone = _LOWER_SURNAME.match(text, at) or _ONE.match(text, at)
            end = alone.end() if alone and _is_name_word(alone.group(0).split()[0]) else None
        if end is None:
            odd = _ODD_INTRO.match(text, at)
            words = re.findall(r"[A-Za-z'’-]+", odd.group(0)) if odd else []
            if odd and re.search(r"[A-Z][a-z]", odd.group(0)) and all(_is_name_word(w) for w in words):
                end = odd.end()
        if end is not None:
            spans.append((at, end))
    for m in I_AM.finditer(text):
        name = NAME.match(text, m.end())
        end = _name_end(text, name) if name else None
        if end is not None and re.match(r"\s*[,.]", text[end:end + 3]) \
                and not any(w.lower() in IDENTITY for w in re.findall(r"[A-Za-z]+", text[m.end():end])):
            spans.append((m.end(), end))
    for m in [*SIGN_OFF.finditer(text), *SIGNATURE_LINE.finditer(text)]:
        name = NAME.match(text, m.end())
        end = _name_end(text, name) if name else None
        if end is None and m.re is SIGN_OFF:   # "Sincerely, Jane D." or "Sincerely, Jane" ending the comment
            short = _FIRST_AND_INITIAL.match(text, m.end())
            end = short.end() if short and _is_name_word(short.group(1)) else None
        if end is not None:
            spans.append((m.end(), end))
    at = 0
    while True:
        name = NAME.search(text, at)
        if not name:
            break
        end = _name_end(text, name)
        if end is not None and BEFORE_CONTACT.match(text, end):
            spans.append((name.start(), end))
            at = end
        else:
            at = name.start() + 1
    return spans


def _last_name_span(text):
    """(start, end) of a name that ends the comment, or None. Skipped when the signature's name is already replaced."""
    if any(_signature_follows(text, m.end()) for m in re.finditer(re.escape(_NAMED), text)):
        return None
    at = max(0, len(text) - SIGNATURE_ZONE)
    while True:
        name = NAME.search(text, at)
        if not name:
            return None
        end = _name_end(text, name)
        before = text[max(0, name.start() - 110):name.start()]
        after_sentence = len(text) <= SHORT_COMMENT and (AFTER_SENTENCE.search(before) or not before.strip())
        if end is not None and _signature_follows(text, end) and (AFTER_THANKS.search(before) or after_sentence):
            return name.start(), end
        at = name.start() + 1


def _replace_spans(text, spans, found):
    """Put the name placeholder over each span, working from the end, and note what was there."""
    kept = []
    for start, end in sorted(set(spans), reverse=True):
        if all(end <= s or start >= e for s, e in kept):
            kept.append((start, end))
            found.append(("NAME", text[start:end]))
            text = text[:start] + _NAMED + text[end:]
    return text


def _put(kind, found, keep=None):
    """A replacement function for re.sub that writes the placeholder and notes what was there."""
    def swap(m):
        """Replace one match unless it is on the keep list. A word in front of a lone city stays unless it is part of the city."""
        whole, front = m.group(0), ""
        if keep is not None and keep.search(whole):
            return whole
        before = m.groupdict().get("before")
        if before and before.strip().lower() not in CITY_FIRST and m.group("city").lower() not in CITY_SECOND:
            whole, front = whole[len(before):], before
        found.append((kind, whole))
        return front + PLACEHOLDER[kind]
    return swap


def _once(text, found):
    """One pass over the text: contact details first, then names."""
    text = EMAIL.sub(_put("EMAIL", found), text)
    text = URL.sub(_put("URL", found), text)
    text = PHONE.sub(_put("PHONE", found), text)
    text = ADDRESS.sub(_put("ADDRESS", found, keep=AGENCY), text)
    text = DOMAIN_BEFORE.sub(_put("URL", found), text)
    text = DOMAIN_AFTER.sub(_put("URL", found), text)

    before = len(found)
    text = _replace_spans(text, _name_spans(text), found)
    last = _last_name_span(text)
    if last:
        text = _replace_spans(text, [last], found)
    for name in {n for kind, n in found[before:] if kind == "NAME" and " " in n}:   # the same full name elsewhere
        text = re.sub(rf"(?<![A-Za-z'’-]){re.escape(name)}(?![A-Za-z'’-])", _put("NAME", found), text)
    while True:   # co-signers: "[name] and Jane Doe", "[name], Ohio Jane Doe, Texas John Roe", then "Jane and [name]"
        spans = []
        for m in [*AND_AFTER.finditer(text), *NEXT_SIGNER.finditer(text)]:
            name = NAME.match(text, m.end())
            end = _name_end(text, name) if name else None
            if end is not None:
                spans.append((m.end(), end))
        for m in re.finditer(re.escape(_NAMED), text):   # "[name] Director Jane Doe Senior Counsel John Roe President"
            at, stop = m.end(), m.end() + SIGNER_ZONE
            while True:
                name = NAME.search(text, at, stop)
                if not name:
                    break
                end = _name_end(text, name, scanning=True)
                if end is not None and TITLED.match(text, end) and not _TWO_LOWER.search(text[m.end():name.start()]):
                    spans.append((name.start(), end))
                    at = end
                else:
                    at = name.start() + 1
        if not spans:
            break
        text = _replace_spans(text, spans, found)
    return AND_BEFORE.sub(lambda m: _put("NAME", found)(m) if _is_name_word(m.group(1)) else m.group(0), text)


def redactions(text):
    """(the redacted text, [(kind, what was removed), ...]) for one comment."""
    found = []
    for _ in range(6):   # repeat until nothing changes, so a second run changes nothing
        new = _once(text, found)
        if new == text:
            break
        text = new
    return text, found


def redact(text):
    """The comment with contact details and signature names replaced by placeholders."""
    return redactions(text)[0]


def check_rows(texts, sample, seed=0):
    """(a row per text, the rows picked for a spot check, counts by kind). About half of the picked rows are texts
    where something was removed and the rest are texts left as they were."""
    rows, kinds = [], Counter()
    for cid, text in zip(texts["comment_id"], texts["text"], strict=True):
        clean, found = redactions(text)
        kinds.update(kind for kind, _ in found)
        rows.append({"comment_id": cid, "removed_count": len(found),
                     "removed": " | ".join(f"{kind}: {was}" for kind, was in found), "redacted_text": clean})
    rng = random.Random(seed)
    changed, same = [r for r in rows if r["removed_count"]], [r for r in rows if not r["removed_count"]]
    rng.shuffle(changed)
    rng.shuffle(same)
    take = min(len(changed), (sample + 1) // 2)
    picked = changed[:take] + same[:sample - take]
    return rows, sorted(picked + changed[take:take + sample - len(picked)], key=lambda r: r["comment_id"]), kinds


def main(argv=None):
    """Redact the pilot texts, one split or every sampled text, print what was removed by kind, and write a check file."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--pilot", action="store_true", help="the 30 pilot texts")
    which.add_argument("--split", choices=["train", "dev", "test"])
    ap.add_argument("--sample", type=int, default=30, help="how many texts go in the check file (default 30)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=dataset.PREDICTIONS, help=f"folder for the check file (default {dataset.PREDICTIONS})")
    ap.add_argument("--assignments", default=dataset.ASSIGNMENTS)
    ap.add_argument("--frozen", default=dataset.FROZEN)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    texts = dataset.load_texts(args.assignments, args.frozen)
    part = "pilot" if args.pilot else args.split or "all"
    if args.pilot:
        texts = texts[texts["pilot"] == "yes"]
    elif args.split:
        texts = texts[texts["split"] == args.split]
    rows, picked, kinds = check_rows(texts, args.sample, args.seed)
    path = dataset.prediction_file(args.out, f"redaction_check_{part}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, ["comment_id", "removed_count", "removed", "redacted_text"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(picked)
    log.info("%d texts, %d with something removed, by kind %s; wrote %d to %s",
             len(rows), sum(bool(r["removed_count"]) for r in rows), dict(kinds), len(picked), path)


if __name__ == "__main__":
    main()
