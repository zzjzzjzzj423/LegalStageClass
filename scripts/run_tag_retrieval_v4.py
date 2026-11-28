"""Select a new label route on held-out tune_train queries, then evaluate final locally."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

from legal_stage_class.concepts import ARTICLE_ONLY, ARTICLE_QUERY, BertTagger, load_concept_vocab, load_weak_labels, read_tag_map
from legal_stage_class.data import load_dataset
from legal_stage_class.embedding_cache import corpus_cache_identity
from legal_stage_class.metrics import evaluate
from legal_stage_class.offline_annotation import taxonomy_from_file
from legal_stage_class.retrieval import BM25, tag_overlap_topk, weighted_rrf
from legal_stage_class.tag_retrieval import LabelEvidence, LabelRanker, LearnedLabelDecoder, TagOverlapLabelDecoder
from legal_stage_class.util import read_jsonl, write_json, write_jsonl


ARTIFACTS = ROOT / "artifacts/query-tagging"
DEFAULT_LABELS = ROOT / "artifacts/concept-comparison/paired-review-v3-55348a-1235q"
DEFAULT_MODEL = ARTIFACTS / "version-comparison-20261108-233025-511202/v3/tagger"
DEFAULT_COMPARISON = ARTIFACTS / "final-comparison-20261108-234822-229813"
DEFAULT_WEIGHTS = (0.22, 0.44, 0.34)
POOL = 1000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(tagger, ids, texts, path, reusable=None):
    existing = path if path.is_file() else reusable
    if existing is not None and existing.is_file():
        with np.load(existing, allow_pickle=False) as saved:
            if saved["ids"].tolist() != ids or saved["model_id"].item() != tagger.model_id:
                raise ValueError(f"BERT scores belong to a different model or query set: {existing}")
            return saved["scores"], saved["vectors"]
    scores, vectors = [], []
    for start in range(0, len(ids), 24):
        p, z = tagger.score_batch(texts[start:start + 24])
        scores.append(p)
        vectors.append(z)
    p, z = np.concatenate(scores), np.concatenate(vectors)
    np.savez_compressed(path, ids=np.asarray(ids), model_id=tagger.model_id, scores=p, vectors=z)
    return p, z


def run_metrics(ids, rankings, qrels):
    top = {qid: [aid for aid, _ in row[:10]] for qid, row in zip(ids, rankings, strict=True)}
    report = evaluate(top, qrels)
    report.pop("per_query")
    hit10 = sum(bool(set(ranked) & qrels[qid]) for qid, ranked in top.items())
    report.update({"hit_at_10": hit10 / len(ids), "hit_at_10_count": hit10,
                   "hit_at_1_count": round(report["hit_at_1"] * len(ids))})
    return report


def fuse(*routes, weights):
    return [weighted_rrf(list(items), list(weights), 10) for items in zip(*routes, strict=True)]


def parse_weights(value):
    try:
        weights = tuple(map(float, value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use numeric BM25,Dense,Label weights") from exc
    if len(weights) != 3 or any(not math.isfinite(w) or w < 0 for w in weights) or not math.isclose(sum(weights), 1.0):
        raise argparse.ArgumentTypeError("provide three non-negative weights that sum to 1")
    return weights


def select(ranker, probabilities, aliases, predicted, decoder, ids, refs, bm25, baseline):
    results = []
    best = None
    for mode in ("bert", "hybrid", "learned"):
        for clean, idf, length in ((False, 0.0, 0.0), (True, 0.5, 0.12), (True, 1.0, 0.24)):
            channel = {"mode": mode, "clean": clean, "idf_power": idf, "length_penalty": length}
            signals = ranker.channels(probabilities, aliases, predicted, **channel)
            for fine, scope, leaf in ((1.,0.,0.), (1.,.55,0.), (1.,.55,.65), (1.,.55,1.25),
                                      (1.,.8,2.), (.75,1.,3.), (.65,1.4,5.), (.85,1.6,0.)):
                weights = {"fine": fine, "scope": scope, "leaf": leaf}
                ranks = ranker.topk(ranker.compose(signals, predicted, decoder.leaf_columns, **weights), POOL)
                pure = run_metrics(ids, ranks, refs)
                hybrid = run_metrics(ids, fuse(bm25, ranks, weights=(.60,.40)), refs)
                # Both retrieval stages matter: require the route to stand on its own as well as improve fusion.
                score = .34*pure["hit_at_1"] + .16*pure["hit_at_10"] + .34*hybrid["hit_at_1"] + .16*hybrid["hit_at_10"]
                result = {"channel": channel, "weights": weights, "label_only": pure,
                          "bm25_label_fusion": hybrid, "selection_score": score}
                results.append(result)
                key = (score, hybrid["ndcg_at_10"], pure["ndcg_at_10"])
                if best is None or key > best[0]:
                    best = (key, result)
    return {"selected": best[1], "candidates": sorted(results, key=lambda row: -row["selection_score"]),
            "old_label_only": run_metrics(ids, baseline, refs),
            "old_bm25_label_fusion": run_metrics(ids, fuse(bm25, baseline, weights=(.6,.4)), refs),
            "bm25_only": run_metrics(ids, bm25, refs)}


def cached_dense(data, ids, comparison, *, allowed_by_query=None):
    src = read_json(comparison / "dense_sources.json")
    if src["query_ids"] != ids:
        raise ValueError("saved final query embeddings do not match the current final split")
    key, identity = corpus_cache_identity(data["dataset_hash"], data["corpus"], endpoint=src["endpoint"], model=src["model"])
    if key != src["corpus_cache_key"] or identity != src["corpus_identity"]:
        raise ValueError("saved corpus embeddings do not match the dataset")
    count, dim = len(data["corpus"]), src["vector_dimension"]
    cache = ROOT / ".cache/legal-stage-class" / f"{key}.f32"
    if cache.stat().st_size != count*dim*4:
        raise ValueError("invalid corpus embedding file size")
    vectors = np.memmap(cache, mode="r", dtype="<f4", shape=(count, dim)).astype(np.float64)
    query_cache = Path(src["query_vectors_path"])
    if not query_cache.is_file():
        query_cache = ROOT / ".cache/legal-stage-class" / query_cache.name
    queries = np.load(query_cache, allow_pickle=False).astype(np.float64)
    if queries.shape != (len(ids), dim):
        raise ValueError("invalid saved final query embedding shape")
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    article_ids = np.array([row["article_id"] for row in data["corpus"]])
    ties = np.argsort(np.argsort(article_ids))
    rows = []
    if allowed_by_query is not None:
        columns = {aid: i for i, aid in enumerate(article_ids.tolist())}
        for qid, query in zip(ids, queries, strict=True):
            candidates = np.array(sorted(columns[aid] for aid in allowed_by_query[qid]), dtype=np.intp)
            scores = vectors[candidates] @ query
            ix = np.lexsort((ties[candidates], -scores))[:POOL]
            rows.append([(article_ids[candidates[i]].item(), float(scores[i])) for i in ix])
        return rows, {"model": src["model"], "endpoint": src["endpoint"], "corpus_cache_key": key, "live_requests": 0}
    for start in range(0, len(ids), 32):
        for scores in queries[start:start+32] @ vectors.T:
            ix = np.lexsort((ties, -scores))[:POOL]
            rows.append([(article_ids[i].item(), float(scores[i])) for i in ix])
    return rows, {"model": src["model"], "endpoint": src["endpoint"], "corpus_cache_key": key, "live_requests": 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    p.add_argument("--evaluate-final", action="store_true", help="evaluate the already frozen validation selection")
    p.add_argument("--selection", type=Path, help="reuse validation.json from a previous validation run")
    p.add_argument("--tag-weights", type=parse_weights, default=DEFAULT_WEIGHTS, help="BM25,Dense,Label weights")
    p.add_argument("--query-similarity", choices=("text-bert", "label-overlap"), default="text-bert")
    args = p.parse_args()
    match_by_labels = args.query_similarity == "label-overlap"
    route_name = "v6" if match_by_labels else "v4"
    if args.selection is not None and not args.evaluate_final:
        p.error("--selection requires --evaluate-final")
    frozen_path = args.selection or args.output/"validation.json"
    if args.evaluate_final and not frozen_path.is_file():
        p.error(f"validation selection not found: {frozen_path}")
    if args.evaluate_final and (args.output/"final_metrics.json").exists():
        p.error("choose a new output directory for final evaluation")
    if not args.evaluate_final and frozen_path.exists():
        p.error("choose a new output directory for validation")
    args.output.mkdir(parents=True, exist_ok=True)
    vocab_path = args.labels / "concept_vocab.json"
    vocab = load_concept_vocab(vocab_path)
    spec = read_json(vocab_path)
    dataset_hash = spec["source"]["dataset_hash"]
    dataset = load_dataset(ROOT/"data/processed/stard"/dataset_hash)
    tagger = BertTagger(vocab, args.model_dir, pipeline=ARTICLE_QUERY, threshold=None)
    if tagger.dataset_hash != dataset_hash or not tagger.model_id:
        raise ValueError("a compatible trained BERT checkpoint is required")
    train_ids = list(tagger.training_query_ids)
    tune_ids = set(dataset["splits"]["tune_train"])
    final_ids = dataset["splits"]["final"]
    if not train_ids or len(set(train_ids)) != len(train_ids) or not set(train_ids) < tune_ids or tune_ids.intersection(final_ids):
        raise ValueError("expected disjoint training, held-out tune_train, and final queries")
    valid_ids = sorted(tune_ids - set(train_ids))
    query_text = {row["query_id"]: row["text"] for row in dataset["queries"]}
    qrels = {qid: set() for qid in train_ids+valid_ids+(final_ids if args.evaluate_final else [])}
    for pair in dataset["qrels"]:
        if pair["query_id"] in qrels and pair["relevance"] > 0:
            qrels[pair["query_id"]].add(pair["article_id"])
    if any(not row for row in qrels.values()):
        raise ValueError("expected relevant articles for every query")
    article_tags = {row["article_id"]:set(row["concepts"]) for row in load_weak_labels(args.labels/"article-only/weak_labels.jsonl", vocab, ARTICLE_ONLY)}
    weak = {row["query_id"]: set(row["concepts"]) for row in read_jsonl(args.labels/"article-query/weak_labels.jsonl") if "query_id" in row}
    article_ids = [row["article_id"] for row in dataset["corpus"]]
    if set(article_ids) != article_tags.keys() or not set(train_ids) <= weak.keys():
        raise ValueError("existing article and training query labels are incomplete")
    print(f"[labels] {len(train_ids)} train, {len(valid_ids)} holdout, {len(article_ids)} articles", flush=True)
    rules = read_json(args.labels/"pair_review.json").get("new_concepts", [])
    evidence = LabelEvidence(vocab, spec["kinds"], taxonomy_from_file(ROOT/"configs/legal_concept_taxonomy_v2.txt"),
                             {row["label"]: row["pattern"] for row in rules})
    original, cleaned, title_only = evidence.index(dataset["corpus"], article_tags,
                                    {row["law_id"]: row["canonical_law_name"] for row in dataset["laws"]})
    print(f"[labels] separated {title_only} fine label assignments supported only by a law title", flush=True)
    training_labels = [weak[qid] for qid in train_ids]
    training_refs = [qrels[qid] for qid in train_ids]
    if match_by_labels:
        decoder = TagOverlapLabelDecoder(training_labels, training_refs, evidence, article_ids, cleaned)
    else:
        train_texts = [query_text[qid] for qid in train_ids]
        _, training_vectors = encode(tagger, train_ids, train_texts, args.output/"train_bert.npz", frozen_path.parent/"train_bert.npz")
        decoder = LearnedLabelDecoder(train_texts, training_vectors, training_labels,
                                      training_refs, evidence, article_ids, cleaned)
    ranker = LabelRanker(evidence, original, cleaned, article_ids)
    split = "final" if args.evaluate_final else "validation"
    ids = final_ids if args.evaluate_final else valid_ids
    texts = [query_text[qid] for qid in ids]
    probabilities, representations = encode(tagger, ids, texts, args.output/f"{split}_bert.npz", frozen_path.parent/f"{split}_bert.npz")
    alias_scores = evidence.query_aliases(texts)
    concept_ids = [concept["concept_id"] for concept in tagger.concepts]
    query_labels = [{concept_ids[j] for j in np.flatnonzero(row >= tagger.threshold)} or {concept_ids[int(row.argmax())]}
                    for row in probabilities]
    predicted = decoder.predict(query_labels) if match_by_labels else decoder.predict(texts, representations)
    identity = {"dataset_hash": dataset_hash,"bert_model_id": tagger.model_id, "train_query_ids": train_ids,
                "validation_query_ids": valid_ids, "labels": str(args.labels.resolve()), "title_only_assignments": title_only}
    if not args.evaluate_final:
        bm25_path = args.comparison/"v3/rrf-weight-sweep/validation_rank_inputs.jsonl"
        cached = {row["query_id"]: row for row in read_jsonl(bm25_path)} if bm25_path.is_file() else {}
        if cached.keys() == set(ids):
            bm25 = [cached[qid]["bm25"] for qid in ids]
        else:
            index = BM25(dataset["corpus"])
            bm25 = [index.topk(text, POOL) for text in texts]
        baseline = [tag_overlap_topk(tags, article_tags, POOL) for tags in query_labels]
        print("[labels] comparing 72 route configurations on the held-out set", flush=True)
        result = select(ranker, probabilities, alias_scores, predicted, decoder, ids, qrels, bm25, baseline)
        write_json(frozen_path, {"identity": identity, "query_similarity": args.query_similarity, **result})
        print(json.dumps({k:v for k,v in result.items() if k!="candidates"}, ensure_ascii=False), flush=True)
        return

    frozen = read_json(frozen_path)
    if frozen["identity"] != identity:
        raise ValueError("validation selection belongs to a different dataset, training split, model, or labels")
    selection_similarity = frozen.get("query_similarity", "text-bert")
    if not match_by_labels and selection_similarity != args.query_similarity:
        raise ValueError("v4 requires a selection validated with the text and BERT similarity")
    output = args.output / "final_metrics.json"
    chosen = frozen["selected"]
    print("[labels] using the frozen validation configuration on final", flush=True)
    new = ranker.topk(ranker.compose(ranker.channels(probabilities, alias_scores, predicted, **chosen["channel"]),
                                     predicted, decoder.leaf_columns, **chosen["weights"]), POOL)
    old_tags, old_metadata = read_tag_map(args.comparison/"v3/final_query_tags.json")
    if set(old_tags) != set(ids) or old_metadata["dataset_hash"] != dataset_hash or old_metadata["model_id"] != tagger.model_id:
        raise ValueError("saved comparison labels do not match this run")
    old = [tag_overlap_topk(old_tags[qid], article_tags, POOL) for qid in ids]
    bm25_by_id = {row["query_id"]: row["ranking"] for row in read_jsonl(args.comparison/"common_bm25_rankings.jsonl")}
    bm25 = [bm25_by_id[qid] for qid in ids]
    dense, provenance = cached_dense(dataset, ids, args.comparison)
    rows = []
    for weights in ((.4,.4,.2),(.03,.94,.03),(.1,.78,.12),(.1,.7,.2),(.05,.75,.2),(.05,.70,.25),
                    (.1,.6,.3),(.05,.65,.3),(0.,.7,.3),(.05,.55,.4),(.05,.45,.5),(0.,.4,.6)):
        rows.append({"weights": weights, "v3": run_metrics(ids, fuse(bm25,dense,old,weights=weights), qrels),
                     route_name: run_metrics(ids, fuse(bm25,dense,new,weights=weights), qrels)})
    fused = fuse(bm25, dense, new, weights=args.tag_weights)
    selected_metrics = run_metrics(ids, fused, qrels)
    run_dir = args.output/"retrieval"
    write_json(run_dir/"metrics.json", {"weights": args.tag_weights, **selected_metrics})
    similarity_metadata = {"query_similarity": args.query_similarity, "selection_query_similarity": selection_similarity,
                           "query_label_threshold": tagger.threshold} if match_by_labels else {}
    write_json(run_dir/"manifest.json", {"dataset_hash":dataset_hash,"model_id":tagger.model_id,
               "selection":str(frozen_path.resolve()),"channel":chosen["channel"], "label_weights":chosen["weights"],
               "fusion_weights":args.tag_weights,"rrf_constant":60,"candidate_k":POOL,"top_k":10,"dense":provenance,
               **similarity_metadata})
    write_jsonl(run_dir/"rankings.jsonl", ({"query_id":qid,"ranking":[{"article_id":aid,"rank":rank,"score":score}
                 for rank,(aid,score) in enumerate(row,1)]} for qid,row in zip(ids,fused,strict=True)))
    query_weights = ranker.query_weights(probabilities, alias_scores, predicted, mode=chosen["channel"]["mode"],
                                          idf_power=chosen["channel"]["idf_power"])

    def query_evidence():
        for i, qid in enumerate(ids):
            labels = {}
            for name, scores in query_weights.items():
                columns = np.flatnonzero(evidence.group[name])
                labels[name] = [{"concept_id":evidence.ids[columns[j]],"name":evidence.names[columns[j]],"score":float(scores[i,j]),
                                 "literal_alias":bool(alias_scores[i,columns[j]])}
                                for j in np.argsort(-scores[i],kind="stable") if scores[i,j]>0]
            leaves = [{"article_id":decoder.seen_articles[j],"score":float(predicted["leaf"][i,j])}
                      for j in np.argsort(-predicted["leaf"][i],kind="stable")[:5] if predicted["leaf"][i,j]>0]
            row = {"query_id":qid,"labels":labels,"learned_provision_labels":leaves}
            if match_by_labels:
                row["bert_query_labels"] = sorted(query_labels[i])
                row["similar_training_queries"] = [
                    {"query_id":train_ids[j], "overlap_count":int(count),
                     "shared_labels":sorted(query_labels[i] & training_labels[j]),
                     "reference_article_ids":sorted(training_refs[j])}
                    for j, count in zip(predicted["neighbor_indices"][i], predicted["neighbor_overlap_counts"][i], strict=True)
                    if count > 0
                ]
            yield row

    write_jsonl(args.output/"final_label_evidence.jsonl", query_evidence())
    result = {"frozen_configuration": chosen, "query_count": len(ids), "dense_source": provenance,
              "old_label_only": run_metrics(ids, old, qrels), "new_label_only": run_metrics(ids, new, qrels),
              "dense_only": run_metrics(ids, dense, qrels), "fusion_comparisons": rows,
              "selected_fusion": {"weights":args.tag_weights, **selected_metrics}, **similarity_metadata}
    write_json(output, result)
    write_jsonl(args.output/"final_label_rankings.jsonl", ({"query_id":qid,"ranking":rank} for qid,rank in zip(ids,new,strict=True)))
    print(json.dumps(result["selected_fusion"], ensure_ascii=False), flush=True)
    print(f"[labels] saved final metrics: {run_dir/'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
