import json
from pathlib import Path

import pytest

import legal_stage_class.cli as cli
import legal_stage_class.concept_experiment as experiment
from legal_stage_class.concepts import (
    ARTICLE_ONLY,
    ARTICLE_QUERY,
    BertTagger,
    load_concept_vocab,
    load_tag_map,
    normalize_vocab,
    save_concept_vocab,
    save_tag_map,
    save_weak_labels,
)
from legal_stage_class.data import load_dataset, prepare_stard
from legal_stage_class.experiment import ExperimentRunner, RunOptions
from legal_stage_class.retrieval import rrf, tag_overlap_topk, weighted_rrf
from legal_stage_class.util import read_jsonl, write_json, write_jsonl


def _write_raw(root: Path) -> None:
    root.mkdir()
    (root / "corpus.jsonl").write_text(
        "\n".join([
            json.dumps({"id": 1, "name": "劳动法第一条", "content": "保护劳动者合法权益"}, ensure_ascii=False),
            json.dumps({"id": 2, "name": "劳动法第二条", "content": "劳动关系适用本法"}, ensure_ascii=False),
            json.dumps({"id": 3, "name": "合同法第十条", "content": "合同可以书面订立"}, ensure_ascii=False),
        ]) + "\n", encoding="utf-8")
    (root / "queries.json").write_text(json.dumps([
        {"query_id": 11, "问题": "劳动者权益如何保护", "match_id": [1]},
        {"query_id": 12, "问题": "劳动关系如何认定", "match_id": [2]},
        {"query_id": 13, "问题": "合同要书面吗", "match_id": [3]},
    ], ensure_ascii=False), encoding="utf-8")
    (root / "qrels.train.tsv").write_text("11\t0\t1\t1\n12\t0\t2\t1\n", encoding="utf-8")
    (root / "qrels.dev.tsv").write_text("13\t0\t3\t1\n", encoding="utf-8")


class FakeSiliconFlow:
    endpoint = "https://test.invalid/v1/embeddings"
    model = "test-model"

    def __init__(self, ledger, **_kwargs):
        self.ledger = ledger

    def embed(self, texts, operation):
        self.ledger.add(provider="siliconflow", operation=operation, elapsed_ms=1, usage={"total_tokens": len(texts)}, request_id="sf-test", cost_per_1k=0)
        return [[float(len(text)), float(index + 1)] for index, text in enumerate(texts)]


class FakeTagger:
    def tag(self, _text):
        return {"c_labor"}


def test_normalize_vocab_assigns_stable_sorted_ids_and_dedupes():
    concepts = normalize_vocab([
        {"name": "劳动合同", "description": "a"},
        {"name": "劳动合同", "description": "b"},
        {"name": "侵权", "description": "c"},
    ])
    assert len(concepts) == 2
    ids = [concept["concept_id"] for concept in concepts]
    assert ids == sorted(ids)
    assert all(concept_id.startswith("c_") for concept_id in ids)


def test_tag_overlap_topk_ranks_by_overlap_and_drops_zero_overlap():
    article_tags = {"a": {"x", "y"}, "b": {"x"}, "c": {"z"}}
    ranking = tag_overlap_topk({"x", "y"}, article_tags, 10)
    assert [article_id for article_id, _ in ranking] == ["a", "b"]


def test_weighted_rrf_applies_per_ranking_weights():
    r1 = [("a", 1.0), ("b", 0.5)]
    r2 = [("b", 1.0), ("a", 0.5)]
    assert weighted_rrf([r1, r2], [1.0, 1.0], 10)[0][0] == "a"
    assert weighted_rrf([r1, r2], [1.0, 100.0], 10)[0][0] == "b"


def test_rrf_equals_weighted_rrf_with_unit_weights():
    rankings = [[("a", 1.0), ("b", 0.5)], [("b", 1.0), ("a", 0.5)]]
    assert rrf(rankings, 10) == weighted_rrf(rankings, [1.0, 1.0], 10)


def test_tag_map_roundtrip(workspace_tmp):
    path = workspace_tmp / "tags.json"
    save_tag_map(path, {"1": {"a", "b"}, "2": ["c"]})
    assert load_tag_map(path) == {"1": {"a", "b"}, "2": {"c"}}


def test_concept_vocab_roundtrip(workspace_tmp):
    path = workspace_tmp / "vocab.json"
    concepts = [{"concept_id": "c_x", "name": "x", "description": "d"}]
    save_concept_vocab(path, concepts)
    assert load_concept_vocab(path) == concepts


def test_during_tagging_arm_writes_artifacts_and_records_tag_metadata(workspace_tmp, monkeypatch):
    raw = workspace_tmp / "raw"
    _write_raw(raw)
    dataset = prepare_stard(raw, workspace_tmp / "processed")
    vocab_path = workspace_tmp / "concept_vocab.json"
    save_concept_vocab(vocab_path, [
        {"concept_id": "c_labor", "name": "劳动", "description": "劳动关系与劳动权益"},
        {"concept_id": "c_contract", "name": "合同", "description": "合同订立与履行"},
    ])
    tags_path = workspace_tmp / "article_tags.json"
    save_tag_map(tags_path, {"1": {"c_labor"}, "2": {"c_labor"}, "3": {"c_contract"}})
    monkeypatch.setattr(experiment, "SiliconFlow", FakeSiliconFlow)
    monkeypatch.setattr(experiment, "_make_tagger", lambda _options, _concepts: FakeTagger())
    destination = ExperimentRunner().run(dataset, RunOptions(
        strategy="during_tagging", query_ids=["11", "12", "13"], run_id="during",
        run_root=workspace_tmp / "runs", candidate_k=3, cache_root=workspace_tmp / "cache",
        article_tags_path=tags_path, concept_vocab_path=vocab_path,
        tagger_kind="bert", bert_model_dir=workspace_tmp / "model",
    ))
    assert {path.name for path in destination.iterdir()} == {"manifest.json", "rankings.jsonl", "metrics.json", "latency_cost.jsonl", "provider_ledger.jsonl"}
    rankings = [json.loads(line) for line in (destination / "rankings.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("tagging" in row and row["tagging"]["query_concepts"] == ["c_labor"] for row in rankings)
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["parameters"]["tag_weights"] == [0.4, 0.4, 0.2]
    assert manifest["parameters"]["tagger_kind"] == "bert"


def test_two_tagging_pipelines_keep_labels_and_retrieval_separate(workspace_tmp, monkeypatch, capsys):
    raw = workspace_tmp / "raw"
    _write_raw(raw)
    dataset = prepare_stard(raw, workspace_tmp / "processed")
    data = load_dataset(dataset)
    queries = {row["query_id"]: row["text"] for row in data["queries"]}
    annotations = workspace_tmp / "annotations"
    dataset_args = ["--dataset", str(dataset)]
    cli.main(["concepts", "annotate", *dataset_args, "--output", str(annotations)])
    vocab = annotations / "concept_vocab.json"
    concepts = load_concept_vocab(vocab)
    concept_ids = [concept["concept_id"] for concept in concepts]
    labor_id = next(concept["concept_id"] for concept in concepts if concept["name"] == "劳动关系认定")
    concept_args = [*dataset_args, "--vocab", str(vocab)]
    article_rows = read_jsonl(annotations / ARTICLE_ONLY / "weak_labels.jsonl")
    mixed_rows = read_jsonl(annotations / ARTICLE_QUERY / "weak_labels.jsonl")
    assert {row["article_id"] for row in article_rows} == {"1", "2", "3"}
    assert mixed_rows[:len(article_rows)] == article_rows
    query_rows = mixed_rows[len(article_rows):]
    assert {row["query_id"] for row in query_rows} == set(data["splits"]["tune_train"])
    assert all(row["concepts"] and set(row["concepts"]) <= set(concept_ids) for row in mixed_rows)

    inferred = []

    def fake_tag_batch(_tagger, texts):
        inferred.extend(texts)
        return [{labor_id} for _ in texts]

    monkeypatch.setattr(BertTagger, "tag_batch", fake_tag_batch)
    monkeypatch.setattr(experiment, "SiliconFlow", FakeSiliconFlow)
    article_maps = {}
    for pipeline in (ARTICLE_ONLY, ARTICLE_QUERY):
        model_dir = workspace_tmp / pipeline / "model"
        write_json(model_dir / "concept_labels.json", {"pipeline": pipeline, "model_id": pipeline, "concept_ids": concept_ids})
        article_maps[pipeline] = model_dir.parent / "article_tags.json"
        query_tags = model_dir.parent / "query_tags.json"
        extra = ["--output-queries", str(query_tags)] if pipeline == ARTICLE_QUERY else []
        cli.main(["concepts", "tag", *concept_args, "--pipeline", pipeline, "--model-dir", str(model_dir),
                  "--output-articles", str(article_maps[pipeline]), *extra])
        assert load_tag_map(article_maps[pipeline]).keys() == {"1", "2", "3"}
        if pipeline == ARTICLE_QUERY:
            assert load_tag_map(query_tags).keys() == {"11", "12"}
        else:
            assert not query_tags.exists()
        assert queries["13"] not in inferred
        inferred.clear()

        run_root = workspace_tmp / "runs"
        cli.main(["run", *dataset_args, "--strategy", "during_tagging", "--pipeline", pipeline,
                  "--query-ids", "11,13", "--run-id", pipeline, "--run-root", str(run_root),
                  "--cache-root", str(workspace_tmp / "cache"), "--concept-vocab", str(vocab),
                  "--article-tags", str(article_maps[pipeline]), "--bert-model-dir", str(model_dir)])
        assert inferred == [queries["11"], queries["13"]]  # also infer for a query present in the offline map
        inferred.clear()
        manifest = json.loads((run_root / pipeline / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["parameters"]["concept_pipeline"] == pipeline
        assert manifest["parameters"]["tag_model_id"] == pipeline

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *dataset_args, "--strategy", "during_tagging", "--pipeline", ARTICLE_QUERY,
                  "--query-ids", "13", "--concept-vocab", str(vocab), "--article-tags", str(article_maps[ARTICLE_ONLY]),
                  "--bert-model-dir", str(workspace_tmp / ARTICLE_QUERY / "model")])
    assert exc.value.code == 2
    assert "does not match this pipeline" in capsys.readouterr().err


def test_mixed_training_rejects_a_final_query(workspace_tmp, monkeypatch, capsys):
    from scripts import train_tagger

    raw = workspace_tmp / "raw"
    _write_raw(raw)
    dataset = prepare_stard(raw, workspace_tmp / "processed")
    final_query = next(row for row in load_dataset(dataset)["queries"] if row["query_id"] == "13")
    vocab = workspace_tmp / "concept_vocab.json"
    save_concept_vocab(vocab, [{"concept_id": "c_x", "name": "x", "description": "test"}])
    weak_labels = workspace_tmp / "mixed.jsonl"
    save_weak_labels(weak_labels, [{"article_id": "1", "text": "article", "concepts": ["c_x"]},
                                   {**final_query, "concepts": ["c_x"]}])
    monkeypatch.setattr(train_tagger, "_train", lambda *_args: pytest.fail("must reject the query before training"))
    with pytest.raises(SystemExit) as exc:
        train_tagger.main(["--dataset", str(dataset), "--vocab", str(vocab),
                           "--weak-labels", str(weak_labels), "--output", str(workspace_tmp / "model")])
    assert exc.value.code == 2
    assert "query_id=13 is not a matching tune_train query" in capsys.readouterr().err


def test_final_retrieval_uses_saved_query_and_article_tags(workspace_tmp, monkeypatch, capsys):
    raw = workspace_tmp / "raw"
    _write_raw(raw)
    dataset = prepare_stard(raw, workspace_tmp / "processed")
    vocab = workspace_tmp / "vocab.json"
    save_concept_vocab(vocab, [
        {"concept_id": "c_labor", "name": "劳动", "description": "劳动权益"},
        {"concept_id": "c_contract", "name": "合同", "description": "合同关系"},
    ])
    article_labels = workspace_tmp / "weak_labels.jsonl"
    save_weak_labels(article_labels, [
        {"article_id": row["article_id"], "text": f"{row['name']}\n{row['content']}",
         "concepts": ["c_contract" if row["article_id"] == "3" else "c_labor"]}
        for row in load_dataset(dataset)["corpus"]
    ])
    query_tags = workspace_tmp / "final_query_tags.json"
    identity = {"dataset_hash": dataset.name, "pipeline": ARTICLE_QUERY, "split": "final",
                "kind": "queries", "threshold": 0.7, "model_id": "saved-bert"}
    save_tag_map(query_tags, {"13": {"c_contract"}}, identity=identity)
    monkeypatch.setattr(experiment, "SiliconFlow", FakeSiliconFlow)
    monkeypatch.setattr(experiment, "_make_tagger", lambda *_: pytest.fail("saved retrieval must not run BERT again"))
    run_root = workspace_tmp / "runs"
    args = ["run", "--strategy", "during_tagging", "--dataset", str(dataset), "--query-ids", "13",
            "--concept-vocab", str(vocab), "--article-weak-labels", str(article_labels),
            "--query-tags", str(query_tags), "--tag-weights", "0,0,1",
            "--run-root", str(run_root), "--cache-root", str(workspace_tmp / "cache")]
    cli.main([*args, "--run-id", "final"])
    metrics = json.loads((run_root / "final" / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_root / "final" / "manifest.json").read_text(encoding="utf-8"))
    assert metrics["query_count"] == 1 and metrics["hit_at_1"] == 1
    assert manifest["tag_cache_sources"] == {"article_tags": "weak_labels", "query_tags": "saved_predictions"}
    assert manifest["parameters"]["tag_model_id"] == "saved-bert"

    save_tag_map(query_tags, {"13": {"c_contract"}}, identity={**identity, "dataset_hash": "different"})
    with pytest.raises(SystemExit):
        cli.main([*args, "--run-id", "wrong-dataset"])
    assert "query tags must come from final predictions" in capsys.readouterr().err
    assert not (run_root / "wrong-dataset").exists()


def test_tag_queries_exports_only_final_predictions(workspace_tmp, monkeypatch, capsys):
    raw = workspace_tmp / "raw"
    _write_raw(raw)
    dataset = prepare_stard(raw, workspace_tmp / "processed")
    vocab = workspace_tmp / "vocab.json"
    save_concept_vocab(vocab, [
        {"concept_id": "c_a", "name": "劳动", "description": "劳动权益"},
        {"concept_id": "c_b", "name": "合同", "description": "合同关系"},
    ])
    model = workspace_tmp / "tagger"
    metadata = {
        "pipeline": ARTICLE_QUERY, "concept_ids": ["c_a", "c_b"],
        "dataset_hash": dataset.name, "training_query_ids": ["11", "12"], "model_id": "model-test",
        "prediction_threshold": 0.4,
    }
    write_json(model / "concept_labels.json", metadata)
    inferred = []

    class Scores:
        def tolist(self):
            return [[0.10, 0.35]]

    def fake_probabilities(_tagger, texts):
        inferred.extend(texts)
        return Scores()

    monkeypatch.setattr(BertTagger, "_probabilities", fake_probabilities)
    monkeypatch.setattr(cli, "load_dataset", lambda _: pytest.fail("query export needs only the query files"))
    output = workspace_tmp / "final_query_tags.json"
    args = ["concepts", "tag-queries", "--dataset", str(dataset), "--vocab", str(vocab), "--model-dir", str(model)]
    cli.main([*args, "--output", str(output)])
    assert inferred == ["合同要书面吗"]
    assert load_tag_map(output) == {"13": {"c_b"}}
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["identity"]["split"] == "final"
    assert payload["identity"]["threshold"] == 0.4
    assert payload["predictions"][0]["used_top1_fallback"] is True
    assert payload["predictions"][0]["labels"] == [{"concept_id": "c_b", "name": "合同", "score": 0.35}]

    write_json(model / "concept_labels.json", {**metadata, "training_query_ids": ["11", "13"]})
    invalid_output = workspace_tmp / "invalid.json"
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--output", str(invalid_output)])
    assert exc.value.code == 2
    assert "from tune_train only" in capsys.readouterr().err
    assert inferred == ["合同要书面吗"]
    assert not invalid_output.exists()


def test_final_export_rejects_nearly_constant_predictions(workspace_tmp, monkeypatch, capsys):
    dataset = workspace_tmp / "dataset"
    final_ids = [str(index) for index in range(20)]
    write_jsonl(dataset / "queries.jsonl", [
        {"query_id": "train", "text": "training example"},
        *({"query_id": query_id, "text": f"final question {query_id}"} for query_id in final_ids),
    ])
    write_json(dataset / "splits.json", {"tune_train": ["train"], "final": final_ids})
    vocab = workspace_tmp / "vocab.json"
    save_concept_vocab(vocab, [{"concept_id": "c_x", "name": "common", "description": "frequent tag"}])
    model = workspace_tmp / "tagger"
    write_json(model / "concept_labels.json", {
        "pipeline": ARTICLE_QUERY, "concept_ids": ["c_x"],
        "dataset_hash": dataset.name, "training_query_ids": ["train"], "model_id": "collapsed-test",
    })

    class Scores:
        def __init__(self, size):
            self.size = size

        def tolist(self):
            return [[0.229]] * self.size

    monkeypatch.setattr(BertTagger, "_probabilities", lambda _tagger, texts: Scores(len(texts)))
    output = workspace_tmp / "final_query_tags.json"
    with pytest.raises(SystemExit):
        cli.main(["concepts", "tag-queries", "--dataset", str(dataset), "--vocab", str(vocab),
                  "--model-dir", str(model), "--output", str(output)])
    assert "nearly identical top labels and scores" in capsys.readouterr().err
    assert not output.exists()
