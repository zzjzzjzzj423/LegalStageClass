import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from legal_stage_class.tag_retrieval import LabelEvidence, LabelRanker, LearnedLabelDecoder, TagOverlapLabelDecoder


def _fixture():
    vocab = [
        {"concept_id": "detail", "name": "运费留置"},
        {"concept_id": "facet", "name": "条文功能：法律后果"},
        {"concept_id": "scope", "name": "法规：货物运输管理条例"},
        {"concept_id": "topic", "name": "主题：合同"},
    ]
    evidence = LabelEvidence(vocab, {c["concept_id"]: c["concept_id"] for c in vocab},
                             {"运费留置": ("合同", {"货物运输", "留置货物"})}, {})
    corpus = [
        {"article_id": "2", "law_id": "law", "content": "承运人可以留置货物。"},
        {"article_id": "10", "law_id": "law", "content": "本条例由有关部门解释。"},
        {"article_id": "3", "law_id": "law", "content": "申请人应当提交材料。"},
    ]
    tags = {row["article_id"]: {"scope", "topic", "detail"} for row in corpus}
    raw, clean, title_only = evidence.index(corpus, tags, {"law": "货物运输管理条例"})
    return evidence, raw, clean, title_only, [r["article_id"] for r in corpus]


def test_literal_label_outranks_same_label_inherited_from_law_title():
    evidence, raw, clean, title_only, ids = _fixture()
    assert title_only == 2
    ranker = LabelRanker(evidence, raw, clean, ids)
    aliases = evidence.query_aliases(["可以留置货物吗？"])
    predictions = {name: np.zeros_like(aliases) for name in ("neighbors", "ridge")}
    options = {"mode": "learned", "idf_power": .5, "length_penalty": .12}
    original = ranker.channels(np.zeros_like(aliases), aliases, predictions, clean=False, **options)["detail"]
    corrected = ranker.channels(np.zeros_like(aliases), aliases, predictions, clean=True, **options)["detail"]
    assert [a for a, _ in ranker.topk(original, 2)[0]] == ["10", "2"]
    assert [a for a, _ in ranker.topk(corrected, 2)[0]] == ["2", "10"]


def test_provision_labels_come_only_from_supplied_training_relevance():
    evidence, _, clean, _, ids = _fixture()
    decoder = LearnedLabelDecoder(["运费没付可以留置货物吗", "条例由什么部门解释"],
                                  np.array([[1., 0.], [0., 1.]], dtype=np.float32),
                                  [{"topic"}, {"topic"}], [{"2"}, {"10"}], evidence, ids, clean)
    predicted = decoder.predict(["没付运费能否留置货物"], np.array([[.9, .1]], dtype=np.float32))
    assert decoder.seen_articles == ["2", "10"]
    assert predicted["leaf"][0, 0] > predicted["leaf"][0, 1]
    assert predicted["neighbors"][0, evidence.columns["scope"]] > 0


def test_query_matches_use_shared_label_counts_and_skip_unmatched_training_pairs():
    evidence, _, clean, _, ids = _fixture()
    decoder = TagOverlapLabelDecoder(
        [{"topic"}, {"detail", "topic", "facet"}, {"detail"}],
        [{"2"}, {"10"}, {"3"}], evidence, ids, clean,
    )
    result = decoder.predict([{"detail", "topic"}, {"scope"}])
    assert result["neighbor_indices"][0].tolist() == [1, 0, 2]
    assert result["neighbor_overlap_counts"][0].tolist() == [2, 1, 1]
    np.testing.assert_allclose(result["neighbors"][0], [.25, .5, .25] @ decoder.targets)
    assert result["neighbor_overlap_counts"][1].tolist() == [0, 0, 0]
    for key in ("neighbors", "ridge", "leaf"):
        assert not result[key][1].any()
