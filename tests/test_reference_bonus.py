import pytest

pytest.importorskip("numpy")

from legal_stage_class.reference_bonus import BonusConfig, ReferenceBonusRanker


def test_a_reference_can_rank_with_zero_direct_overlap_and_without_label_transfer():
    ranker = ReferenceBonusRanker(
        {"a": {"x", "y"}, "b": {"x"}, "c": {"other"}, "d": {"other"}},
        {"1": {"x", "other"}, "2": {"x"}, "3": {"other"}},
        {"1": {"c"}, "2": {"b"}, "3": {"d"}},
    )
    query = ranker.prepare({"x", "y"}, [1, 2])
    assert query.neighbor_matches == [("1", 1), ("2", 1)]
    assert query.topk(BonusConfig()) == [("a", 2.0), ("b", 1.0)]
    assert query.topk(BonusConfig("linear", 1, 3.0)) == [("c", 3.0), ("a", 2.0), ("b", 1.0)]
    assert query.topk(BonusConfig("linear", 2, 3.0)) == [("b", 4.0), ("c", 3.0), ("a", 2.0)]


def test_cap_reorders_ties_at_the_candidate_limit():
    ranker = ReferenceBonusRanker(
        {"a": {"x", "y"}, "b": {"x", "y", "z"}}, {"q": {"unused"}}, {"q": {"a"}},
    )
    query = ranker.prepare({"x", "y", "z"}, [0], pool=1)
    assert query.topk(BonusConfig(), 1) == [("b", 3.0)]
    assert query.topk(BonusConfig("cap-2"), 1) == [("a", 2.0)]


def test_directory_limits_labels_before_topk_without_changing_v7_neighbor_votes():
    ranker = ReferenceBonusRanker(
        {"a": {"x", "y"}, "b": {"x", "y"}, "c": {"x"}, "d": {"other"}, "outside": {"other"}},
        {"1": {"x", "y"}, "2": {"x"}},
        {"1": {"outside", "d"}, "2": {"outside"}},
    )
    config = BonusConfig("cap-1", 2, 2, "frequency")
    full = ranker.prepare({"x", "y"}, [2], curves=(config.curve,))
    scoped = ranker.prepare({"x", "y"}, [2], pool=1, curves=(config.curve,), allowed_ids={"c", "d"})

    assert scoped.neighbor_matches == full.neighbor_matches == [("1", 2), ("2", 1)]
    assert scoped.topk(config, 1) == [("c", 1.0)]
    assert scoped.topk(config, 2) == [("c", 1.0), ("d", 1.0)]
    assert dict(full.topk(config))["d"] == dict(scoped.topk(config))["d"]
    assert full.topk(config, 1) == [("outside", 2.0)]


def test_support_bonus_is_normalized_by_the_whole_neighborhood():
    ranker = ReferenceBonusRanker(
        {"a": {"x"}, "b": {"other"}, "c": {"other"}},
        {"1": {"x", "y"}, "2": {"x"}}, {"1": {"b", "c"}, "2": {"b"}},
    )
    query = ranker.prepare({"x", "y"}, [1, 2])
    assert query.bonuses[1, "support"].tolist() == pytest.approx([0, .5 / 3, .5 / 3])
    assert query.bonuses[2, "support"].tolist() == pytest.approx([0, 1 / 3.5, .5 / 3.5])
    assert query.topk(BonusConfig("linear", 2, .99, "sqrt-support"))[0] == ("a", 1.0)


def test_rarity_scoring_keeps_its_own_candidate_prefix():
    article_tags = {"a": {"common"}, "z": {"rare"}, **{str(i): {"common"} for i in range(12)}}
    ranker = ReferenceBonusRanker(article_tags, {"q": {"unused"}}, {"q": {"a"}})
    query = ranker.prepare({"common", "rare"}, [], pool=1, curves=("rarity-linear",))
    assert query.topk(BonusConfig(), 1)[0][0] == "0"
    assert query.topk(BonusConfig("rarity-linear"), 1)[0][0] == "z"


def test_frequency_lift_distinguishes_equally_supported_references():
    ranker = ReferenceBonusRanker(
        {"a": {"other"}, "b": {"other"}}, {"1": {"x"}, "2": {"x"}, "3": {"y"}},
        {"1": {"a"}, "2": {"b"}, "3": {"a"}},
    )
    query = ranker.prepare({"x"}, [2], bonus_modes=("frequency-lift",))
    assert query.topk(BonusConfig("linear", 2, 1.0, "frequency"))[0][0] == "a"
    assert query.topk(BonusConfig("linear", 2, 1.0, "frequency-lift"))[0][0] == "b"


def test_soft_direct_labels_can_rank_an_article_without_changing_neighbors():
    ranker = ReferenceBonusRanker(
        {"a": {"x"}, "b": {"extra"}}, {"1": {"x"}, "2": {"extra"}},
        {"1": {"a"}, "2": {"b"}},
    )
    query = ranker.prepare({"x"}, [2], pool=1, curves=("soft:linear",),
                           direct_label_weights={"soft": {"x": .25, "extra": .8}})
    assert query.neighbor_matches == [("1", 1)]
    assert query.topk(BonusConfig("soft:linear"), 1) == [("b", .8)]


def test_agreement_bonus_discounts_references_without_a_direct_match():
    ranker = ReferenceBonusRanker(
        {"a": {"x"}, "b": {"other"}}, {"1": {"x"}, "2": {"x"}},
        {"1": {"a"}, "2": {"b"}},
    )
    query = ranker.prepare({"x"}, [2], bonus_modes=("frequency-agree",))
    assert query.bonuses[2, "frequency"].tolist() == [1.0, 1.0]
    assert query.bonuses[2, "frequency-agree"].tolist() == [1.0, .25]
