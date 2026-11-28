"""Tune direct label scores and training reference bonuses, then replay final retrieval."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

from run_tag_retrieval_v4 import (
    ARTIFACTS, DEFAULT_COMPARISON, DEFAULT_LABELS, DEFAULT_MODEL, ROOT,
    cached_dense, fuse, parse_weights, read_json, run_metrics,
)
import numpy as np

from legal_stage_class.concepts import ARTICLE_ONLY, load_concept_vocab, load_weak_labels, read_tag_map
from legal_stage_class.data import load_dataset
from legal_stage_class.reference_bonus import BONUS_MODES, CURVES, SUPPORT_MODES, BonusConfig, ReferenceBonusRanker
from legal_stage_class.retrieval import tag_overlap_topk, weighted_rrf
from legal_stage_class.util import read_jsonl, write_json, write_jsonl


FINAL_CONFIG = BonusConfig(curve="cap-1", neighbors=75, bonus=2, bonus_mode="frequency")
DEFAULT_WEIGHTS = (0.16, 0.52, 0.32)
LEGACY_WEIGHTS = (0.40, 0.40, 0.20)
# Original tuning artifact, kept as the baseline for historical sweeps.
DEFAULT_SELECTION = ARTIFACTS / "v7-reference-bonus-full/validation.json"
V6_RANKINGS = ARTIFACTS / "eval-v6-20261109-225106-043415/final_label_rankings.jsonl"
NEIGHBORS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
BONUSES = (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12)
VALIDATION_WEIGHTS = (0.20, 0.34)
POOL = 1000
FUSION_PREFIX = 80
DIRECT_BERT_PROFILES = {
    # Minimum probability, maximum labels, and extra weighting.
    "hardp": (None, None, "none"),
    "hardidf": (None, None, "rarity"),
    "soft55": (.55, 24, "none"),
    "soft60": (.60, 16, "fine"),
    "softidf55": (.55, 24, "rarity"),
    "softidf65": (.65, 16, "rarity"),
}


def bert_direct_weights(ids, tags, curves, identity, ranker, split="final"):
    sources = sorted({curve.partition(":")[0] for curve in curves if ":" in curve})
    if not sources:
        return {}
    unknown = set(sources) - DIRECT_BERT_PROFILES.keys()
    if unknown:
        raise ValueError(f"unknown direct BERT scoring profiles: {sorted(unknown)}")
    meta = read_json(DEFAULT_MODEL / "concept_labels.json")
    label_ids = meta["concept_ids"]
    kinds = read_json(DEFAULT_LABELS / "concept_vocab.json")["kinds"]
    cache = ARTIFACTS / "v4-label-retrieval" / f"{split}_bert.npz"
    with np.load(cache, allow_pickle=False) as cached:
        if cached["model_id"].item() != identity["bert_model_id"] or set(cached["ids"].tolist()) != set(ids):
            raise ValueError("cached BERT probabilities must match the checkpoint and split")
        scores = {qid: row for qid, row in zip(cached["ids"].tolist(), cached["scores"], strict=True)}
    fine_weight = {"detail": 1.0, "scope": 1.0, "topic": .5, "facet": .6}
    result = {}
    for qid in ids:
        probabilities = scores[qid]
        order = np.argsort(-probabilities, kind="stable")
        hard_ids = {label_ids[i] for i in order if probabilities[i] >= identity["prediction_threshold"]} or {label_ids[order[0]]}
        if hard_ids != tags[qid]:
            raise ValueError(f"cached probabilities and BERT tags disagree on query {qid}")
        result[qid] = {}
        for source in sources:
            floor, limit, extra = DIRECT_BERT_PROFILES[source]
            if floor is None:
                selected = [i for i in order if label_ids[i] in hard_ids]
                floor = .60
            else:
                selected = [i for i in order[:limit] if probabilities[i] > floor] or [order[0]]
            peak = float(probabilities[selected[0]]) - floor
            weights = {}
            for i in selected:
                label = label_ids[i]
                value = max(float(probabilities[i]) - floor, 0) / peak if peak > 0 else 1.0
                if extra == "rarity":
                    value *= ranker.rarity.get(label, 1.0)
                if extra == "fine":
                    value *= fine_weight[kinds[label]]
                weights[label] = value
            result[qid][source] = weights
    return result


def inputs():
    meta = read_json(DEFAULT_MODEL / "concept_labels.json")
    data = load_dataset(ROOT / "data/processed/stard" / meta["dataset_hash"])
    train_ids = set(meta["training_query_ids"])
    tuning_ids = set(data["splits"]["tune_train"])
    final_ids = set(data["splits"]["final"])
    if not train_ids < tuning_ids or tuning_ids & final_ids:
        raise ValueError("training, validation, and final queries must be disjoint")
    concepts = load_concept_vocab(DEFAULT_LABELS / "concept_vocab.json")
    article_tags = {row["article_id"]: set(row["concepts"]) for row in load_weak_labels(
        DEFAULT_LABELS / "article-only/weak_labels.jsonl", concepts, ARTICLE_ONLY)}
    if article_tags.keys() != {row["article_id"] for row in data["corpus"]}:
        raise ValueError("the v3 labels must cover every article")
    train_tags = {row["query_id"]: set(row["concepts"]) for row in read_jsonl(
        DEFAULT_LABELS / "article-query/weak_labels.jsonl") if row.get("query_id") in train_ids}
    if train_tags.keys() != train_ids:
        raise ValueError("the v3 labels must cover every training query")
    training_refs = reference_map(data, train_ids)
    ranker = ReferenceBonusRanker(article_tags, train_tags, training_refs)
    identity = {"dataset_hash": meta["dataset_hash"], "bert_model_id": meta["model_id"],
                "prediction_threshold": meta["prediction_threshold"], "training_query_ids": sorted(train_ids),
                "validation_query_ids": sorted(tuning_ids - train_ids), "label_bundle": DEFAULT_LABELS.name}
    return data, article_tags, ranker, identity


def reference_map(data, ids):
    refs = {qid: set() for qid in ids}
    for row in data["qrels"]:
        if row["query_id"] in refs and row["relevance"] > 0:
            refs[row["query_id"]].add(row["article_id"])
    if any(not articles for articles in refs.values()):
        raise ValueError("every evaluated query needs a reference article")
    return refs


def validation_inputs(ids):
    path = DEFAULT_COMPARISON / "v3/rrf-weight-sweep/validation_rank_inputs.jsonl"
    rows = {row["query_id"]: row for row in read_jsonl(path)}
    if rows.keys() != set(ids):
        raise ValueError("cached v3 rankings must match the holdout query IDs")
    return [set(rows[qid]["tags"]) for qid in ids], [rows[qid]["bm25"] for qid in ids]


def validation_grid(ranker, configs, ids, tags, bm25, refs, direct_weights=None):
    """Score the whole grid with the same lexical ID tie break as weighted_rrf."""
    n, size = len(ids), len(configs)
    results = np.empty((n, size, 3, 2), dtype=bool)
    rank_quality = np.empty((n, size, 3), dtype=np.float32)
    coverage = np.empty((n, size), dtype=bool)
    curves = tuple(sorted({config.curve for config in configs}))
    curve_ids = {curve: j for j, curve in enumerate(curves)}
    curve_index = np.array([curve_ids[c.curve] for c in configs])
    limits = sorted({c.neighbors for c in configs if c.neighbors})
    signal_keys = sorted({(c.neighbors, c.bonus_mode) for c in configs})
    bonus_modes = tuple(sorted({mode for _, mode in signal_keys}))
    signal_ids = {key: j for j, key in enumerate(signal_keys)}
    signal_index = np.array([signal_ids[c.neighbors, c.bonus_mode] for c in configs])
    scales = np.array([c.bonus for c in configs])[:, None]
    discount = 1 / np.log2(np.arange(2, 12))

    for qi, (qid, query_tags, bm_ranks) in enumerate(zip(ids, tags, bm25, strict=True)):
        bm_prefix = tuple(aid for aid, _ in bm_ranks[:FUSION_PREFIX])
        prepared = ranker.prepare(query_tags, limits, extra_candidates=bm_prefix, curves=curves, bonus_modes=bonus_modes,
                                  direct_label_weights=direct_weights.get(qid) if direct_weights else None)
        article_ids = prepared.article_ids
        columns = {aid: j for j, aid in enumerate(article_ids)}
        bm_rank = {aid: j for j, (aid, _) in enumerate(bm_ranks, 1)}
        bm_positions = np.array([columns[aid] for aid in bm_prefix])
        bm_values = np.array([bm_rank.get(aid, np.inf) for aid in article_ids])
        truth = np.array([aid in refs[qid] for aid in article_ids])
        ideal = discount[:min(10, len(refs[qid]))].sum()
        direct = np.stack([prepared.direct_score(curve) for curve in curves])
        signals = np.stack([prepared.bonuses.get(key, np.zeros_like(prepared.overlaps)) for key in signal_keys])
        scores = direct[curve_index] + scales * signals[signal_index]
        order = np.argsort(-scores, axis=1, kind="stable")
        label_prefix = order[:, :FUSION_PREFIX]
        positive_prefix = np.take_along_axis(scores, label_prefix, axis=1) > 0
        top_hits = truth[label_prefix[:, :10]] & positive_prefix[:, :10]
        results[qi, :, 0] = np.column_stack((top_hits[:, 0], top_hits.any(axis=1)))
        rank_quality[qi, :, 0] = top_hits @ discount / ideal
        ref_positions = np.flatnonzero(truth)
        inverse = np.empty(order.shape, dtype=np.int32)
        np.put_along_axis(inverse, order, np.arange(1, len(article_ids) + 1, dtype=np.int32)[None, :], axis=1)
        coverage[qi] = ((inverse[:, ref_positions] <= POOL) & (scores[:, ref_positions] > 0)).any(axis=1)

        # With two routes, outside both prefixes the fused score is at most
        # 1/(60+81), below the score of ten items from the dominant BM25 route.
        bm_label_rank = np.where((scores[:, bm_positions] > 0) & (inverse[:, bm_positions] <= POOL),
                                 inverse[:, bm_positions], np.inf)
        combined_ids = np.concatenate((np.broadcast_to(bm_positions, (size, len(bm_positions))), label_prefix), axis=1)
        label_only = positive_prefix & (bm_values[label_prefix] > FUSION_PREFIX)
        for j, label_weight in enumerate(VALIDATION_WEIGHTS, 1):
            bm_weight = 1.0 - label_weight
            bm_scores = bm_weight / (60 + bm_values[bm_positions]) + label_weight / (60 + bm_label_rank)
            label_scores = bm_weight / (60 + bm_values[label_prefix]) + label_weight / (60 + np.arange(1, label_prefix.shape[1] + 1))
            combined_scores = np.concatenate((bm_scores, np.where(label_only, label_scores, -np.inf)), axis=1)
            top = np.lexsort((combined_ids, -combined_scores), axis=1)[:, :10]
            matched = truth[np.take_along_axis(combined_ids, top, axis=1)]
            results[qi, :, j] = np.column_stack((matched[:, 0], matched.any(axis=1)))
            rank_quality[qi, :, j] = matched @ discount / ideal
    return results, rank_quality, coverage


def objectives(hits, quality):
    weights = np.array([0.30, 0.35, 0.35])
    mean_hits = hits.mean(axis=0)
    score = (mean_hits.mean(axis=2) * weights).sum(axis=1)
    ndcg = quality.mean(axis=0) @ weights
    return score, ndcg


def sweep(ranker, ids, tags, bm25, refs):
    coarse = [BonusConfig(curve) for curve in CURVES]
    coarse.extend(BonusConfig(curve, limit, bonus, mode)
                  for curve, limit, bonus, mode in product(CURVES, NEIGHBORS, BONUSES, BONUS_MODES))
    print(f"[v7] round 1: {len(coarse)} settings on {len(ids)} held-out queries", flush=True)
    hits, quality, coverage = validation_grid(ranker, coarse, ids, tags, bm25, refs)
    score, ndcg = objectives(hits, quality)
    ordered = sorted(range(len(coarse)), key=lambda j: (-score[j], -ndcg[j], j))
    seeds = [coarse[j] for j in ordered if coarse[j].neighbors][:8]
    seeds += [next(coarse[j] for j in ordered if coarse[j].neighbors and coarse[j].bonus_mode == mode) for mode in BONUS_MODES]
    known = set(coarse)
    fine = []
    for config in seeds:
        center = config.neighbors
        nearby = {max(1, center - 2), max(1, center - 1), center, center + 1, center + 2, round(center * 1.25)}
        for limit, ratio in product(sorted(nearby), (0.625, 0.875, 1.0, 1.125, 1.375)):
            candidate = BonusConfig(config.curve, limit, round(config.bonus * ratio, 5), config.bonus_mode)
            if candidate not in known:
                known.add(candidate)
                fine.append(candidate)
    print(f"[v7] round 2: {len(fine)} nearby settings", flush=True)
    more_hits, more_quality, more_coverage = validation_grid(ranker, fine, ids, tags, bm25, refs)
    # Probe the plateau around the leading large neighborhoods and allow
    # stronger bonuses before freezing any configuration for final.
    extended_neighbors = (48, 64, 72, 80, 88, 92, 94, 95, 96, 97, 100, 104, 112, 128, 144, 160, 192, 224, 256)
    extended = [BonusConfig(curve, limit, bonus, mode) for curve, limit, bonus, mode in product(
        ("sqrt", "linear", "cap-2", "step-0.25"), extended_neighbors,
        (1, 1.5, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64), BONUS_MODES)
        if BonusConfig(curve, limit, bonus, mode) not in known]
    print(f"[v7] round 3: {len(extended)} settings with wider neighbor and bonus ranges", flush=True)
    wide_hits, wide_quality, wide_coverage = validation_grid(ranker, extended, ids, tags, bm25, refs)
    configs = coarse + fine + extended
    hits = np.concatenate((hits, more_hits, wide_hits), axis=1)
    quality = np.concatenate((quality, more_quality, wide_quality), axis=1)
    coverage = np.concatenate((coverage, more_coverage, wide_coverage), axis=1)
    score, ndcg = objectives(hits, quality)
    ordered = sorted(range(len(configs)), key=lambda j: (-score[j], -ndcg[j], configs[j].neighbors, j))

    def summary(j):
        return {"config": asdict(configs[j]), "selection_score": float(score[j]),
                "label_only_hits": hits[:, j, 0].sum(axis=0).tolist(),
                "bm25_label20_hits": hits[:, j, 1].sum(axis=0).tolist(),
                "bm25_label34_hits": hits[:, j, 2].sum(axis=0).tolist(),
                "label_top1000_hit_count": int(coverage[:, j].sum()),
                "ndcg_at_10": quality[:, j].mean(axis=0).tolist()}

    chosen = ordered[0]
    light = next(j for j in ordered if 0 < configs[j].bonus <= 2)
    # Cross-check the fast grid against the normal ranker and fusion for the
    # selected configuration and the v3 baseline.
    for j in {chosen, light, configs.index(BonusConfig())}:
        config = configs[j]
        ranking = [ranker.prepare(t, [config.neighbors]).topk(config) for t in tags]
        checks = [run_metrics(ids, ranking, refs)]
        for weight in VALIDATION_WEIGHTS:
            fused = [weighted_rrf([b, a], [1 - weight, weight], 10) for b, a in zip(bm25, ranking, strict=True)]
            checks.append(run_metrics(ids, fused, refs))
        assert [(r["hit_at_1_count"], r["hit_at_10_count"]) for r in checks] == [tuple(x) for x in hits[:, j].sum(axis=0)]

    k_profile = {str(limit): summary(next(j for j in ordered if configs[j].neighbors == limit))
                 for limit in sorted({c.neighbors for c in configs})}
    return {"selected": summary(chosen), "light_bonus": summary(light), "v3": summary(configs.index(BonusConfig())),
            "configuration_count": len(configs), "round_counts": [len(coarse), len(fine), len(extended)],
            "query_count": len(ids), "best_by_neighbor_count": k_profile,
            "best_by_curve": {curve: summary(next(j for j in ordered if configs[j].curve == curve)) for curve in CURVES},
            "best_by_bonus_mode": {mode: summary(next(j for j in ordered if configs[j].neighbors and configs[j].bonus_mode == mode)) for mode in BONUS_MODES},
            "all_settings": [summary(j) for j in ordered],
            "validation_note": "Label-only and BM25+label selection on holdout. Dense is available only for final."}


def final_bert_tags(ids, identity):
    tags, meta = read_tag_map(DEFAULT_COMPARISON / "v3/final_query_tags.json")
    if (tags.keys() != set(ids) or not meta or meta.get("model_id") != identity["bert_model_id"]
            or meta.get("threshold") != identity["prediction_threshold"]):
        raise ValueError("cached BERT predictions must match the v3 model and final split")
    return tags


def evaluate_final(data, article_tags, ranker, identity, selection, out, weights):
    config = FINAL_CONFIG
    alternatives = {}
    if selection is not None:
        if selection["identity"] != identity:
            raise ValueError("v7 selection belongs to a different split, model or label bundle")
        config = BonusConfig(**selection["selected"]["config"])
        alternative_key = "light_bonus" if "light_bonus" in selection else "best_unconstrained_support"
        alternatives[alternative_key] = BonusConfig(**selection[alternative_key]["config"])
    ids = data["splits"]["final"]
    refs = reference_map(data, ids)
    tags = final_bert_tags(ids, identity)
    base = [tag_overlap_topk(tags[qid], article_tags, POOL) for qid in ids]
    configs = (config, *alternatives.values())
    curves = tuple(c.curve for c in configs)
    neighbors = [c.neighbors for c in configs]
    bonus_modes = tuple(c.bonus_mode for c in configs)
    direct_weights = bert_direct_weights(ids, tags, curves, identity, ranker)
    prepared = [ranker.prepare(tags[qid], neighbors, curves=curves, bonus_modes=bonus_modes,
                               direct_label_weights=direct_weights.get(qid)) for qid in ids]
    labels = [row.topk(config, POOL) for row in prepared]
    bm_by_id = {row["query_id"]: row["ranking"] for row in read_jsonl(DEFAULT_COMPARISON / "common_bm25_rankings.jsonl")}
    bm25 = [bm_by_id[qid] for qid in ids]
    dense, provenance = cached_dense(data, ids, DEFAULT_COMPARISON)
    routes = {"v3": base, "v7": labels}
    routes.update({f"v7_{name}": [row.topk(alternative, POOL) for row in prepared]
                   for name, alternative in alternatives.items()})
    if V6_RANKINGS.is_file():
        rows = {row["query_id"]: row["ranking"] for row in read_jsonl(V6_RANKINGS)}
        if rows.keys() == set(ids):
            routes["v6"] = [rows[qid] for qid in ids]
    fixed = (weights, DEFAULT_WEIGHTS, LEGACY_WEIGHTS, (0.22, 0.44, 0.34), (0.03, 0.94, 0.03), (0.10, 0.78, 0.12))
    comparisons = [{"weights": w, **{version: run_metrics(ids, fuse(bm25, dense, route, weights=w), refs)
                                     for version, route in routes.items()}} for w in dict.fromkeys(fixed)]
    selected_fusion = fuse(bm25, dense, labels, weights=weights)
    result = {"config": asdict(config), **{f"{name}_config": asdict(c) for name, c in alternatives.items()},
              "identity": identity, "dense_source": provenance,
              "label_only": {version: run_metrics(ids, route, refs) for version, route in routes.items()},
              "fusion_comparisons": comparisons, "selected_fusion": {"weights": weights, **run_metrics(ids, selected_fusion, refs)}}

    def evidence_rows():
        for qid, row, label_ranks in zip(ids, prepared, labels, strict=True):
            direct = row.direct_score(config.curve)
            full = row.scores(config)
            cols = {aid: j for j, aid in enumerate(row.article_ids)}
            yield {"query_id": qid, "bert_query_labels": sorted(tags[qid]),
                   "similar_training_queries": [{"query_id": tid, "overlap_count": count,
                                                  "reference_article_ids": ranker.references[tid]}
                                                 for tid, count in row.neighbor_matches[:config.neighbors]],
                   "top_label_candidates": [{"article_id": aid, "shared_labels": int(row.overlaps[cols[aid]]),
                                              "direct_score": float(direct[cols[aid]]),
                                              "reference_bonus": float(full[cols[aid]] - direct[cols[aid]])}
                                             for aid, _ in label_ranks[:10]]}

    write_jsonl(out / "final_label_evidence.jsonl", evidence_rows())
    write_jsonl(out / "final_label_rankings.jsonl", ({"query_id": qid, "ranking": row} for qid, row in zip(ids, labels, strict=True)))
    write_jsonl(out / "retrieval/rankings.jsonl", ({"query_id": qid, "ranking": [
        {"article_id": aid, "rank": i, "score": value} for i, (aid, value) in enumerate(row, 1)]}
        for qid, row in zip(ids, selected_fusion, strict=True)))
    write_json(out / "retrieval/metrics.json", result["selected_fusion"])
    write_json(out / "final_metrics.json", result)
    print(json.dumps({"config": result["config"], "label_only": result["label_only"], "selected_fusion": result["selected_fusion"]}, ensure_ascii=False))
    print(f"[v7] saved final metrics: {out / 'final_metrics.json'}", flush=True)


def support_sweep(ranker, ids, tags, bm25, refs):
    configs = [BonusConfig(curve, neighbors, bonus, mode) for curve, neighbors, bonus, mode in product(
        ("linear", "cap-2"), (1, 4, 8, 12, 16, 24, 32, 48, 64, 96, 104, 128, 192, 256),
        (.25, .5, .75, .99, 1.5, 2, 3, 4, 6, 8), SUPPORT_MODES)]
    print(f"[v7] checking {len(configs)} support-normalized settings on {len(ids)} held-out queries", flush=True)
    hits, quality, coverage = validation_grid(ranker, configs, ids, tags, bm25, refs)
    score, ndcg = objectives(hits, quality)
    order = sorted(range(len(configs)), key=lambda j: (-score[j], -ndcg[j], configs[j].neighbors, j))
    rows = [{"config": asdict(configs[j]), "selection_score": float(score[j]),
             "label_only_hits": hits[:, j, 0].sum(axis=0).tolist(),
             "bm25_label20_hits": hits[:, j, 1].sum(axis=0).tolist(),
             "bm25_label34_hits": hits[:, j, 2].sum(axis=0).tolist(),
             "label_top1000_hit_count": int(coverage[:, j].sum())} for j in order]
    return {"selected": next(row for row in rows if row["config"]["bonus"] < 1),
            "best_unconstrained_support": rows[0], "configuration_count": len(configs),
            "query_count": len(ids), "all_settings": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tune", action="store_true")
    mode.add_argument("--tune-support", action="store_true")
    mode.add_argument("--evaluate-final", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="replay a saved tuning selection instead of final v7")
    default_weights_help = ",".join(map(str, DEFAULT_WEIGHTS))
    parser.add_argument("--tag-weights", type=parse_weights,
                        help=f"BM25,Dense,Label weights (final v7 default: {default_weights_help})")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    selection = read_json(args.selection) if args.evaluate_final and args.selection else None
    data, article_tags, ranker, identity = inputs()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.tune or args.tune_support:
        ids = identity["validation_query_ids"]
        tags, bm25 = validation_inputs(ids)
        if args.tune_support:
            result = support_sweep(ranker, ids, tags, bm25, reference_map(data, ids))
        else:
            result = sweep(ranker, ids, tags, bm25, reference_map(data, ids))
        write_json(args.output / "validation.json", {"identity": identity, **result})
        print(json.dumps({k: result[k] for k in ("selected", "light_bonus", "best_unconstrained_support", "v3", "configuration_count", "round_counts") if k in result}, ensure_ascii=False))
    else:
        default_weights = DEFAULT_WEIGHTS if selection is None else LEGACY_WEIGHTS
        evaluate_final(data, article_tags, ranker, identity, selection, args.output, args.tag_weights or default_weights)


if __name__ == "__main__":
    main()
