import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from atf_comments import scoring
from atf_comments.labels import ARGUMENTS, DEMOGRAPHICS, PERSONAL_ROLES, PROFESSIONAL_ROLES, STANCES, role_group
from atf_comments.scoring import merge, multi_label_scores, rollup_sets, score, single_label_scores


def frame(rows):
    """rows: (comment_id, cluster, stance, arguments, professional_roles, personal_roles[, demographics])"""
    rows = [tuple(r) + ([],) * (7 - len(r)) for r in rows]
    cols = ["comment_id", "cluster", "stance", "arguments", "professional_roles", "personal_roles", "demographics"]
    df = pd.DataFrame(rows, columns=cols)
    for c in cols[3:]:
        df[c] = df[c].map(frozenset)
    df["role_group"] = [role_group(p, q) for p, q in zip(df["professional_roles"], df["personal_roles"], strict=True)]
    return df


GOLD = frame([
    ("t1", "1", "oppose", ["safety", "screening"], ["dealer"], []),
    ("t2", "1", "oppose", ["safety"], [], [], ["woman"]),
    ("t3", "2", "support", ["rights", "access"], [], ["firearm_owner"]),
    ("t4", "3", "revisions needed", ["identity_verification"], [], []),
    ("t5", "4", "oppose", ["screening"], ["health_crisis_professional"], []),
    ("t6", "5", "support", ["access"], [], [], ["rural_resident"]),
])


def test_perfect_predictions():
    """Gold scored against itself gives 1 for stance, arguments and role group, with every interval collapsed to [1, 1]."""
    res = score(GOLD, GOLD.copy(), n_boot=200)
    assert res["n_texts"] == 6
    assert res["stance"]["macro_f1"] == 1.0
    assert res["arguments"]["micro_f1"] == 1.0
    assert res["role_group"]["macro_f1"] == 1.0
    assert res["demographics"]["per_label"]["woman"]["f1"] == 1.0
    assert res["label_counts"]["gold"]["personal_roles"]["firearm_owner"] == 1
    assert all(v["ci95"] == [1.0, 1.0] for v in res["bootstrap"]["metrics"].values())


def test_stance_macro_matches_sklearn_and_skips_an_unused_label():
    """Stance macro F1 equals scikit-learn's and leaves out a label that has no examples."""
    pred = ["oppose", "support", "support", "oppose", "oppose", "revisions needed"]
    res = single_label_scores(GOLD["stance"], pred, STANCES)
    assert res["per_label"]["no discernible stance"]["f1"] is None
    assert res["macro_f1"] == round(f1_score(GOLD["stance"], pred, average="macro"), 4)
    assert sum(map(sum, res["confusion_matrix"]["rows_gold_cols_pred"])) == 6


def test_micro_f1_by_hand():
    """Two true positives, one false positive (access) and one miss (safety) give micro F1 = 4/6."""
    gold = [frozenset({"safety"}), frozenset({"safety", "rights"}), frozenset()]
    pred = [frozenset({"safety"}), frozenset({"rights"}), frozenset({"access"})]
    res = multi_label_scores(gold, pred, ARGUMENTS)
    # tp = 2, fp = 1 (access), fn = 1 (safety on the second text)
    assert res["micro_f1"] == round(2 * 2 / (2 * 2 + 1 + 1), 4)
    assert res["per_label"]["access"]["support"] == 0


def test_repeated_or_missing_texts_raise():
    """A repeated text, or a gold text with no prediction, raises an error."""
    with pytest.raises(ValueError, match="repeated comment_id"):
        merge(pd.concat([GOLD, GOLD.iloc[:1]]), GOLD)
    with pytest.raises(ValueError, match="no prediction"):
        merge(GOLD, GOLD.iloc[:5])


def test_extra_predictions_are_ignored():
    """Predictions for texts that are not in the gold labels are ignored."""
    assert len(merge(GOLD, pd.concat([GOLD, frame([("zz", "9", "support", [], [], [])])]))) == 6


def test_bootstrap_is_repeatable_and_counts_families():
    """The bootstrap gives the same intervals twice and reports how many families it resamples."""
    pred = GOLD.copy()
    pred["stance"] = ["oppose", "support", "support", "oppose", "oppose", "support"]
    a = score(GOLD, pred, n_boot=300, seed=1)["bootstrap"]
    assert a == score(GOLD, pred, n_boot=300, seed=1)["bootstrap"]
    assert a["n_families"] == 5
    lo, hi = a["metrics"]["stance_macro_f1"]["ci95"]
    assert lo <= a["metrics"]["stance_macro_f1"]["estimate"] <= hi


def test_bootstrap_estimates_match_sklearn_scores():
    """The bootstrap's point estimates equal the plain scores."""
    rng = np.random.default_rng(0)

    def random_rows():
        """Random labels for 80 texts spread over 30 families."""
        def some(labels, most):
            """A random subset of the labels, with at most `most` of them."""
            return list(rng.choice(labels, rng.integers(0, most + 1), replace=False))
        return [(f"t{i}", str(i % 30), rng.choice(STANCES), some(ARGUMENTS, 2), some(PROFESSIONAL_ROLES, 1),
                 some(PERSONAL_ROLES, 1), some(DEMOGRAPHICS, 1)) for i in range(80)]

    res = score(frame(random_rows()), frame(random_rows()), n_boot=50)
    est = {k: v["estimate"] for k, v in res["bootstrap"]["metrics"].items()}
    assert est["stance_macro_f1"] == res["stance"]["macro_f1"]
    assert est["arguments_micro_f1"] == res["arguments"]["micro_f1"]
    assert est["arguments_macro_f1"] == res["arguments"]["macro_f1"]
    assert est["role_group_macro_f1"] == res["role_group"]["macro_f1"]


def test_rollups_count_any_of_their_argument_labels():
    """A text has SAFETY with any of safety, screening, background checks or identity verification, and LEGAL
    with rights or legal authority. A prediction with a different label of the same rollup still matches it."""
    assert rollup_sets([{"screening", "access"}, {"rights"}, {"access"}, set()]) == [{"SAFETY"}, {"LEGAL"}, set(), set()]
    pred = GOLD.copy()
    pred["arguments"] = [frozenset(s) for s in (["background_checks"], ["safety"], ["access"], ["safety"], [], ["rights"])]
    res = score(GOLD, pred, n_boot=0)["rollups"]
    # gold SAFETY on t1, t2, t4, t5 and LEGAL on t3; predicted SAFETY on t1, t2, t4 and LEGAL on t6
    assert res["per_label"]["SAFETY"] == {"precision": 1.0, "recall": 0.75, "f1": 0.8571, "support": 4}
    assert res["per_label"]["LEGAL"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1}
    assert score(GOLD, GOLD.copy(), n_boot=0)["rollups"]["macro_f1"] == 1.0


def test_texts_without_a_cluster_are_resampled_alone():
    """A text with no cluster is resampled as a family of its own."""
    gold = GOLD.copy()
    gold["cluster"] = ["1", "", "2", "3", "4", "5"]
    assert merge(gold, GOLD)["cluster"].nunique() == 6


def test_command_line_scores_one_split(tmp_path):
    """Of three texts two are in test: the command line scores only those two, with stance accuracy 0.5."""
    cols = "comment_id,stance,arguments,professional_roles,personal_roles,demographics\n"
    nd = "none disclosed"
    (tmp_path / "gold.csv").write_text(cols + f"a,oppose,safety,dealer,{nd},{nd}\nb,support,access,{nd},{nd},{nd}\n"
                                       f"c,oppose,rights,{nd},{nd},{nd}\n", encoding="utf-8")
    (tmp_path / "pred.csv").write_text(cols + f"a,oppose,safety,dealer,{nd},{nd}\nb,oppose,access,{nd},{nd},{nd}\n"
                                       f"c,oppose,rights,{nd},{nd},{nd}\n", encoding="utf-8")
    (tmp_path / "assign.csv").write_text("comment_id,cluster,split,pilot\na,1,test,no\nb,2,test,no\nc,3,train,yes\n",
                                         encoding="utf-8")
    scoring.main(["--gold", str(tmp_path / "gold.csv"), "--pred", str(tmp_path / "pred.csv"), "--assignments",
                  str(tmp_path / "assign.csv"), "--split", "test", "--boot", "100", "--out", str(tmp_path / "r.json")])
    res = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert res["n_texts"] == 2
    assert res["stance"]["accuracy"] == 0.5
