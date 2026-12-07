"""Measure candidate coverage from frozen M3 runs without provider calls."""

from collections import defaultdict
from pathlib import Path
from statistics import mean
import json

import numpy as np

from data.processed.prepare_stard import load_dataset
from legal_stage_class.embedding_cache import corpus_cache_identity
from legal_stage_class.navigation import LocalBgeNavigator
from legal_stage_class.retrieval import BM25, rrf
from legal_stage_class.util import read_jsonl, write_json


RECORD = Path("artifacts/bge-m3-final-308-v6")
RUNS = Path("artifacts/runs")
CACHE = Path(".cache/legal-stage-class")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_run(arm, ids, build):
    run = RUNS / f"bge-m3-v6-final-{arm}"
    manifest = read_json(run / "manifest.json")
    assert manifest["dataset_hash"] == build["dataset_hash"]
    assert manifest["corpus_embedding_cache_key"] == build["cache_key"]
    rows = read_jsonl(run / "rankings.jsonl")
    assert [row["query_id"] for row in rows] == ids
    return rows


def extended_shortlists(post, dataset, build):
    corpus = dataset["corpus"]
    model = build["model"]
    cache_key, identity = corpus_cache_identity(
        dataset["dataset_hash"], corpus,
        endpoint="local://transformers", model=model, provider="local_bge",
    )
    assert cache_key == build["cache_key"]
    metadata = read_json(CACHE / f"{cache_key}.json")
    assert metadata["identity"] == identity
    assert metadata["count"] == len(corpus)
    assert metadata["dimension"] == build["dimension"]
    cache_path = CACHE / f"{cache_key}.f32"
    assert cache_path.stat().st_size == len(corpus) * build["dimension"] * 4

    vectors = np.fromfile(cache_path, dtype=np.float32).reshape(len(corpus), build["dimension"]).astype(np.float64)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    navigator = LocalBgeNavigator(Path("data/processed/file_domains.jsonl"), model, dataset["laws"])
    query_vectors = np.asarray(navigator.embed([row["query"] for row in post], "coverage queries"))
    query_vectors /= np.linalg.norm(query_vectors, axis=1, keepdims=True)
    dense_scores = query_vectors @ vectors.T
    bm25 = BM25(corpus)
    corpus_ids = np.asarray([article["article_id"] for article in corpus])
    law_articles = {}
    for law in dataset["laws"]:
        law_articles[law["law_id"]] = set(law["article_ids"])

    for index, row in enumerate(post):
        allowed = set().union(*(law_articles[law] for law in row["domain_route"]["candidate_law_ids"]))
        assert len(allowed) == row["allowed_article_count"]
        eligible = np.flatnonzero(np.isin(corpus_ids, list(allowed)))
        scores = dense_scores[index, eligible]
        order = np.lexsort((corpus_ids[eligible], -scores))
        dense = list(zip(corpus_ids[eligible[order]].tolist(), scores[order].tolist(), strict=True))
        lexical = bm25.topk(row["query"], len(allowed), allowed)
        shortlist = [article for article, _ in rrf([lexical, dense], 50, 60)]
        assert shortlist[:30] == row["shortlist_article_ids"], row["query_id"]
        yield shortlist


def summarize(rows, widths):
    result = {}
    for width in widths:
        values = [row[str(width)] for row in rows]
        result[str(width)] = {
            "coverage": mean(row["covered"] / row["references"] for row in values),
            "gold_pairs": sum(row["covered"] for row in values),
            "zero_queries": sum(row["covered"] == 0 for row in values),
            "complete_queries": sum(row["covered"] == row["references"] for row in values),
            "mean_scope": mean(row["scope"] for row in values),
        }
    return result


def observation(candidates, gold, scope):
    return {"covered": len(set(candidates) & gold), "references": len(gold), "scope": scope}


def main():
    ids = read_json(Path("configs/stard_final_308_v6.json"))["query_ids"]
    build = read_json(RECORD / "corpus-build.json")
    dataset = load_dataset(Path("data/processed/stard") / build["dataset_hash"])
    gold = defaultdict(set)
    for qrel in dataset["qrels"]:
        if qrel["relevance"] > 0:
            gold[qrel["query_id"]].add(qrel["article_id"])
    assert len(ids) == 308 and sum(len(gold[query]) for query in ids) == 512
    pre = frozen_run("jev_pre_route", ids, build)
    post = frozen_run("jev_post_rerank", ids, build)
    articles_by_law = {}
    for law in dataset["laws"]:
        articles_by_law[law["law_id"]] = set(law["article_ids"])
    article_lengths = {}
    for article in dataset["corpus"]:
        article_lengths[article["article_id"]] = len(article["name"]) + len(article["content"])

    pre_widths = (1, 2, 3)
    post_widths = (20, 30, 40, 50)
    pre_rows = []
    post_rows = []
    for query, pre_row, shortlist in zip(ids, pre, extended_shortlists(post, dataset, build), strict=True):
        selection = pre_row["file_selection"]
        probabilities = selection["probabilities"]
        ranked_laws = sorted(probabilities, key=lambda law: (-probabilities[law], law))
        assert ranked_laws[:2] == selection["selected_law_ids"]
        pre_result = {"query_id": query}
        for width in pre_widths:
            candidates = set().union(*(articles_by_law[law] for law in ranked_laws[:width]))
            pre_result[str(width)] = observation(candidates, gold[query], len(candidates))
        pre_rows.append(pre_result)

        post_result = {"query_id": query, "shortlist_article_ids": shortlist}
        for width in post_widths:
            candidates = shortlist[:width]
            characters = sum(article_lengths[article] for article in candidates)
            post_result[str(width)] = observation(candidates, gold[query], characters)
        post_rows.append(post_result)

    summary = {
        "query_count": len(ids),
        "verified_original_post_prefixes": len(post_rows),
        "pre_scope_unit": "candidate_articles",
        "post_scope_unit": "candidate_title_and_body_characters",
        "pre": summarize(pre_rows, pre_widths),
        "post": summarize(post_rows, post_widths),
    }
    write_json(RECORD / "candidate-coverage.json", {"summary": summary, "pre_rows": pre_rows, "post_rows": post_rows})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
