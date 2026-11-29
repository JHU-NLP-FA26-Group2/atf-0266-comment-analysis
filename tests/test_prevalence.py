import pandas as pd
import pytest

from atf_comments.prevalence import estimate

COLUMNS = ["comment_id", "cluster", "cluster_size", "text_id", "kind", "stratum"]


def template(cluster, copies, others):
    """A template family: `copies` identical comments of its base wording and `others` non-identical ones."""
    n = copies + others
    return ([(f"{cluster}-base{i}", cluster, n, f"{cluster}-t0", "template", "") for i in range(copies)]
            + [(f"{cluster}-v{i}", cluster, n, f"{cluster}-t{i + 1}", "template", "") for i in range(others)])


def run(pop_rows, sampled, labels, family_labels=None, field="stance", **kw):
    """Estimates for a made-up population, a list of (comment_id, stratum) samples and their labels."""
    pop = pd.DataFrame(pop_rows, columns=COLUMNS)
    assign = pd.DataFrame([{"comment_id": c, "cluster": pop.set_index("comment_id").loc[c, "cluster"], "stratum": s}
                           for c, s in sampled], columns=["comment_id", "cluster", "stratum"])
    lab = pd.DataFrame([{"comment_id": c, field: v} for c, v in labels.items()], columns=["comment_id", field])
    return estimate(pop, assign, lab, family_labels or {}, field, n_boot=200, **kw)["categories"]


def test_variants_replace_the_base_label_for_the_non_identical_members_of_a_family():
    rows = template("A", copies=6, others=4)
    out = run(rows, [("A-v0", "template_variant"), ("A-v1", "template_variant")],
              {"A-v0": "oppose", "A-v1": "oppose"}, {"A": {"stance": "support"}})
    assert out["oppose"]["submissions"]["estimate"] == pytest.approx(0.4)  # 4 of the 10 submissions
    assert out["oppose"]["texts"]["estimate"] == pytest.approx(0.8)  # 4 of the 5 distinct wordings
    assert out["oppose"]["families"]["estimate"] == pytest.approx(0.4)
    assert out["oppose"]["submissions"]["ci95"] == [0.4, 0.4]  # both variants agree, so resampling cannot move it


def test_a_big_sample_text_counts_for_all_the_submissions_in_its_cluster():
    rows = [(f"s{i}-{j}", f"c{i}", size, f"x{i}", "pool", "other") for i, size in enumerate([1, 3, 1, 1]) for j in range(size)]
    out = run(rows, [("s0-0", "other"), ("s1-0", "other")], {"s0-0": "oppose", "s1-0": "support"})
    assert out["oppose"]["submissions"]["estimate"] == pytest.approx(0.25)  # 1 of the 4 sampled submissions
    assert out["oppose"]["families"]["estimate"] == pytest.approx(0.5)  # 1 of the 2 sampled clusters
    low, high = out["oppose"]["families"]["ci95"]
    assert low < 0.5 < high  # the two sampled texts disagree, so resampling them moves the estimate


def test_a_template_family_counts_once_in_the_family_view_however_many_submissions_it_has():
    rows = template("A", copies=100, others=0) + template("B", copies=5, others=0)
    out = run(rows, [], {}, {"A": {"stance": "support"}, "B": {"stance": "oppose"}})
    assert out["oppose"]["submissions"]["estimate"] == pytest.approx(5 / 105, abs=1e-3)
    assert out["oppose"]["families"]["estimate"] == pytest.approx(0.5)


def test_short_texts_widen_the_bounds():
    rows = template("A", copies=6, others=4) + [(f"short{i}", f"s{i}", 1, f"s{i}", "short", "") for i in range(2)]
    out = run(rows, [("A-v0", "template_variant")], {"A-v0": "oppose"}, {"A": {"stance": "support"}})
    assert out["oppose"]["submissions_with_short_bounds"] == [pytest.approx(4 / 12, abs=1e-3), pytest.approx(6 / 12, abs=1e-3)]


def test_a_sampled_text_without_a_label_is_refused():
    with pytest.raises(ValueError, match="no label"):
        run(template("A", copies=6, others=4), [("A-v0", "template_variant")], {"A-v0": None}, {"A": {"stance": "support"}})


def test_a_family_with_non_identical_members_but_no_sampled_variant_is_refused():
    with pytest.raises(ValueError, match="no sampled variant"):
        run(template("A", copies=6, others=4), [], {}, {"A": {"stance": "support"}})


def test_a_family_without_a_base_stance_is_refused():
    with pytest.raises(ValueError, match="no base stance"):
        run(template("A", copies=10, others=0), [], {}, {"A": {"stance": None}})


def test_a_multi_label_field_counts_a_text_in_every_label_it_has():
    rows = template("A", copies=6, others=4)
    out = run(rows, [("A-v0", "template_variant"), ("A-v1", "template_variant")],
              {"A-v0": frozenset({"safety", "access"}), "A-v1": frozenset()},
              {"A": {"arguments": frozenset()}}, field="arguments")
    assert out["safety"]["submissions"]["estimate"] == pytest.approx(0.2)  # 2 of the 10 submissions
    assert out["access"]["submissions"]["estimate"] == pytest.approx(0.2)
    assert out["rights"]["submissions"]["estimate"] == 0


def test_a_variant_shared_by_several_submissions_weighs_what_it_stands_for():
    rows = template("A", copies=6, others=0) + [(f"A-v{i}", "A", 10, "A-t1", "template", "") for i in range(3)] \
        + [("A-w0", "A", 10, "A-t2", "template", "")]
    out = run(rows, [("A-v0", "template_variant"), ("A-w0", "template_variant")],
              {"A-v0": "oppose", "A-w0": "support"}, {"A": {"stance": "support"}})
    assert out["oppose"]["submissions"]["estimate"] == pytest.approx(3 / 10, abs=1e-3)  # 3 of the 10 submissions
    assert out["oppose"]["texts"]["estimate"] == pytest.approx(1 / 3, abs=1e-3)  # 1 of the 2 variant wordings, among 3 wordings


def test_the_interval_widens_when_the_sampled_variants_disagree():
    rows = template("A", copies=2, others=8)
    out = run(rows, [("A-v0", "template_variant"), ("A-v1", "template_variant")],
              {"A-v0": "oppose", "A-v1": "support"}, {"A": {"stance": "support"}})
    low, high = out["oppose"]["submissions"]["ci95"]
    assert low < out["oppose"]["submissions"]["estimate"] < high


def test_a_stratum_without_a_sampled_text_is_refused():
    rows = [(f"s{i}", f"c{i}", 1, f"x{i}", "pool", "other") for i in range(3)]
    with pytest.raises(ValueError, match="no sampled text"):
        run(rows, [], {})


def test_a_family_with_no_identical_copies_needs_no_base_stance_and_is_estimated_from_its_variants():
    out = run(template("A", copies=0, others=5), [("A-v0", "template_variant"), ("A-v1", "template_variant")],
              {"A-v0": "oppose", "A-v1": "oppose"}, {"A": {"stance": None}})
    assert all(out["oppose"][view]["estimate"] == 1.0 for view in ("submissions", "texts", "families"))
