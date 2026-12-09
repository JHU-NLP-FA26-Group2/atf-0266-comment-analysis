"""Label lists and file readers shared by the scoring, agreement, validation and LLM code.

The lists follow the codebook's 8-field flat schema (specification 1.0-flat-2026-11-21,
section 2), and notebooks/label.ipynb takes its options from here, so the labeling sheets,
the final test labels and the model predictions all use the same names. Multi-label cells
are joined with ";" the way the notebook saves them.

pandas is imported inside the file readers, so the labeling notebook, which only needs the
lists and the checks in validate.py, runs without the scoring libraries installed.
"""
import logging
import math
import re
from pathlib import Path

log = logging.getLogger(__name__)

SPEC = "1.0-flat-2026-11-21"

STANCES = ["support", "oppose", "revisions needed", "no discernible stance"]
ARGUMENTS = ["screening", "background_checks", "identity_verification", "privacy_data", "safety", "access",
             "dealer_economics", "rights", "legal_authority_procedure", "implementation_feasibility",
             "policy_need_effectiveness", "other"]
NONE_DISCLOSED = "none disclosed"  # the exclusive "nothing here" choice in each of the three buckets
PROFESSIONAL_ROLES = ["dealer", "firearm_industry", "law_enforcement", "military_veteran", "government_official",
                      "health_crisis_professional", "educator", "lawyer", "researcher_scholar", "advocate",
                      "cyber_identity_tech", "delivery_logistics", "other_professional"]
PERSONAL_ROLES = ["firearm_owner", "prospective_buyer", "firearm_participant", "firearm_survivor",
                  "interpersonal_violence_survivor", "suicidal_crisis_experience", "witnessed_violence", "bereaved",
                  "personally_at_risk", "concerned_family_at_risk", "parent_caregiver", "other_personal"]
DEMOGRAPHICS = ["woman", "man", "lgbtqia2s_plus", "race_ethnicity_indigenous", "religion_cultural_identity",
                "rural_resident", "disability_chronic_illness", "immigrant_refugee", "low_income_working_class",
                "other_demographic"]
BUCKETS = {"professional_roles": PROFESSIONAL_ROLES, "personal_roles": PERSONAL_ROLES, "demographics": DEMOGRAPHICS}
MULTI = {"arguments": ARGUMENTS, **BUCKETS}  # every multi-select field, positive labels only
FIELDS = ["stance", "arguments", "arguments_evidence", "professional_roles", "personal_roles", "demographics",
          "roles_evidence", "notes"]
ROLE_GROUPS = ["dealer", "other role", "no role"]
# Computed after coding from the 12 argument labels, with no labeling change (codebook 7.2): a text has the
# rollup when it has any of the listed labels.
ROLLUPS = {"SAFETY": ["safety", "screening", "background_checks", "identity_verification"],
           "LEGAL": ["rights", "legal_authority_procedure"]}
# Each person's finished sheets, tracked in git. The working sheets in data/labeling_sheets are not read.
FINISHED_SHEETS = ["data/pilot_originals", "data/main_labels"]


def _norm(value):
    """The value as lowercase text with runs of whitespace collapsed."""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def _blank(value):
    """True for a missing value, NaN or a cell that holds only whitespace."""
    return value is None or (isinstance(value, float) and math.isnan(value)) or _norm(value) == ""


def parse_stance(value):
    """One stance label, or None if the cell is blank (not labeled yet)."""
    if _blank(value):
        return None
    k = _norm(value)
    if k not in STANCES:
        raise ValueError(f"unknown stance label: {value!r}")
    return k


def parse_multi(value, labels, field):
    """A cell like 'safety;access' turned into a frozenset. "none disclosed" adds nothing."""
    if _blank(value):
        return frozenset()
    out = set()
    for part in str(value).split(";"):
        k = _norm(part)
        if k in ("", NONE_DISCLOSED):
            continue
        if k not in labels:
            raise ValueError(f"unknown {field} label: {part.strip()!r}")
        out.add(k)
    return frozenset(out)


def role_group(professional, personal):
    """Dealer, other role, or no role, from the professional and personal buckets.

    Demographics are not roles and do not count. A comment that discloses dealer and another
    role counts as dealer until the team decides otherwise.
    """
    if "dealer" in professional:
        return "dealer"
    return "other role" if professional or personal else "no role"


def join_labels(labels):
    """The inverse of parse_multi, in the codebook order."""
    order = {lab: i for i, lab in enumerate(STANCES + [lab for labs in MULTI.values() for lab in labs])}
    return ";".join(sorted(labels, key=lambda lab: (order.get(lab, len(order)), lab)))


def load_labels(path):
    """Read a labeling sheet, final label file or prediction file (one row per comment_id).

    Cells are read as text with no NA conversion, so a literal "N/A" in an evidence cell stays "N/A".
    """
    import pandas as pd

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in ["comment_id", "stance", *MULTI] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing} (columns are {list(df.columns)})")
    df["comment_id"] = df["comment_id"].str.strip()
    df["stance"] = df["stance"].map(parse_stance)
    for field, labels in MULTI.items():
        df[field] = df[field].map(lambda v, labels=labels, field=field: parse_multi(v, labels, field))
    df["role_group"] = [role_group(p, q) for p, q in zip(df["professional_roles"], df["personal_roles"], strict=True)]
    log.info("loaded %d rows from %s", len(df), path)
    return df


def load_sheets(folders):
    """All labeler_<name>_<part>.csv sheets in a folder, or in each of several folders, with the name in an annotator column.

    A person's pilot and main sheets get the same annotator name. A sheet that sits in two of the folders
    is refused, because its rows would count twice.
    """
    import pandas as pd

    folders = [folders] if isinstance(folders, (str, Path)) else list(folders)
    paths = sorted(p for folder in folders for p in Path(folder).glob("labeler_*.csv"))
    if not paths:
        raise FileNotFoundError(f"no labeler_*.csv sheets in {', '.join(str(f) for f in folders)}")
    names = [p.name for p in paths]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"the same sheet is in more than one folder: {twice}")
    frames = []
    for p in paths:
        df = load_labels(p)
        df["annotator"] = re.sub(r"_(pilot|main)$", "", p.stem.removeprefix("labeler_"))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_assignments(path):
    """comment_id, cluster (the template family), split and pilot for every sampled text."""
    import pandas as pd

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df[["comment_id", "cluster", "split", "pilot"]]
