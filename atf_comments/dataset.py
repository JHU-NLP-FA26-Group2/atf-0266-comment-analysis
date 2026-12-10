"""Texts and human labels for the models.

Every model reads the frozen text (data/frozen_text.jsonl), the text the coders see, never the
raw comment body. Training labels are the primary reads in the finished sheets (data/pilot_originals
and data/main_labels) for train and dev texts whose stance is filled in, or the same texts' rows of a
final label file once adjudication.py has written one. Test labels are never used here; the final test
labels only go to scoring.py. Model outputs get their own folder, away from the labeling sheets.
"""
import json
import logging
from pathlib import Path

from .labels import FINISHED_SHEETS, MULTI, load_assignments, load_labels, load_sheets

log = logging.getLogger(__name__)

ASSIGNMENTS = "data/labeling_sheets/assignments.csv"
FROZEN = "data/frozen_text.jsonl"
SHEETS = FINISHED_SHEETS
PREDICTIONS = "data/predictions"
FIT_SPLITS = ["train", "dev"]


def load_texts(assignments=ASSIGNMENTS, frozen=FROZEN):
    """One row per sampled text: comment_id, cluster (the template family), split, pilot and the frozen text."""
    text = {}
    with open(frozen, encoding="utf-8") as fh:
        for rec in map(json.loads, fh):
            if rec["record_status"] == "ready":
                text.update({cid: rec["text"] for cid in rec["submission_ids"]})
    df = load_assignments(assignments)
    missing = sorted(set(df["comment_id"]) - set(text))
    if missing:
        raise ValueError(f"{len(missing)} sampled texts are not in {frozen}: {missing[:10]}")
    return df.assign(text=df["comment_id"].map(text)).reset_index(drop=True)


def load_training_labels(texts, sheets=SHEETS, final=None):
    """The labeled train and dev texts: each text's labels next to its family, split and text.

    The labels are the primary reads in the sheets. With a final label file (final) they are that file's rows,
    which hold the logged decision wherever two reads of a text differed. Second reads are left out, and so is
    every test text, labeled or not: the test rows of a final label file are dropped before anything uses them.
    """
    fit = texts[texts["split"].isin(FIT_SPLITS)]
    if final:
        rated = load_labels(final)
        rated = rated[rated["comment_id"].isin(fit["comment_id"]) & rated["stance"].notna()]
    else:
        rated = load_sheets(sheets)
        rated = rated[(rated["role"] == "primary") & rated["stance"].notna()]
    twice = sorted(rated.loc[rated["comment_id"].duplicated(), "comment_id"])
    if twice:
        raise ValueError(f"texts with two primary reads: {twice[:10]}")
    df = fit.merge(rated[["comment_id", "stance", *MULTI, "role_group"]], on="comment_id").reset_index(drop=True)
    log.info("labeled so far: %s", {s: int((df["split"] == s).sum()) for s in FIT_SPLITS})
    return df


def prediction_file(folder, name):
    """Where a model output goes. A folder that holds labeling sheets is refused, so the coders never see predictions."""
    folder = Path(folder)
    if any(folder.glob("labeler_*.csv")):
        raise ValueError(f"{folder} holds labeling sheets; model predictions go in their own folder")
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name
