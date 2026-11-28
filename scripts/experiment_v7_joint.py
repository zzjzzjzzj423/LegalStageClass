"""Explore v7 direct score curves, reference bonuses and neighborhood sizes jointly."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np

from run_tag_retrieval_v7 import (
    ARTIFACTS, DEFAULT_COMPARISON, DEFAULT_SELECTION, POOL, BonusConfig, cached_dense, fuse,
    inputs, read_json, read_jsonl, read_tag_map, reference_map, run_metrics, write_json,
)


WEIGHTS = (0.22, 0.44, 0.34)
PREFIX = 105
NEW_CURVES = ("sqrt", "linear", "cap-2", "cap-3", "log", "step-0.25",
              "rarity-linear", "rarity-sqrt", "rarity-cap-2")
NEW_MODES = ("frequency", "frequency-lift", "overlap-lift", "sharp-overlap", "square-frequency")
NEW_LIMITS = (24, 48, 64, 96, 104, 128, 160, 192, 224, 256, 320, 384, 512)
NEW_BONUSES = (1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48)


def joint_grid(ranker, configs, ids, tags, bm25, dense, refs, *, weights=WEIGHTS, direct_weights=None):
    """Exact top-ten hits for fixed three-way RRF, evaluated in batches."""
    curves = tuple(sorted({c.curve for c in configs}))
    limits = sorted({c.neighbors for c in configs if c.neighbors > 0})
    signals = sorted({(c.neighbors, c.bonus_mode) for c in configs})
    modes = tuple(sorted({mode for _, mode in signals}))
    curve_index = np.array([curves.index(c.curve) for c in configs])
    signal_ids = {key: i for i, key in enumerate(signals)}
    signal_index = np.array([signal_ids[c.neighbors, c.bonus_mode] for c in configs])
    scales = np.array([c.bonus for c in configs])[:, None]
    result = np.empty((len(ids), len(configs), 2), dtype=bool)
    prefix = max(PREFIX, int(70 / max(weights) - 60) + 1)
    for qi, (qid, b, d) in enumerate(zip(ids, bm25, dense, strict=True)):
        # Outside all three prefixes a fused score is at most 1/(60+106).
        # The first ten Dense entries each score at least 0.44/(60+10).
        outer = tuple(sorted({aid for aid, _ in b[:prefix]} | {aid for aid, _ in d[:prefix]}))
        row = ranker.prepare(tags[qid], limits, curves=curves, bonus_modes=modes, extra_candidates=outer,
                             direct_label_weights=direct_weights.get(qid) if direct_weights else None)
        columns = {aid: i for i, aid in enumerate(row.article_ids)}
        outer_columns = np.array([columns[aid] for aid in outer])
        b_rank = {aid: j for j, (aid, _) in enumerate(b, 1)}
        d_rank = {aid: j for j, (aid, _) in enumerate(d, 1)}
        fixed_scores = np.array([weights[0] / (60 + b_rank.get(aid, np.inf)) +
                                 weights[1] / (60 + d_rank.get(aid, np.inf)) for aid in row.article_ids])
        is_outer = np.zeros(len(row.article_ids), dtype=bool)
        is_outer[outer_columns] = True
        relevant = np.array([aid in refs[qid] for aid in row.article_ids])
        direct = np.stack([row.direct_score(curve) for curve in curves])
        bonus = np.stack([row.bonuses.get(key, np.zeros_like(row.overlaps)) for key in signals])
        article_ranks = np.arange(1, len(row.article_ids) + 1, dtype=np.int32)[None, :]
        for start in range(0, len(configs), 1200):
            stop = min(start + 1200, len(configs))
            selected = slice(start, stop)
            scores = direct[curve_index[selected]] + scales[selected] * bonus[signal_index[selected]]
            order = np.argsort(-scores, axis=1, kind="stable")
            label = order[:, :prefix]
            positive = np.take_along_axis(scores, label, axis=1) > 0
            inverse = np.empty(order.shape, dtype=np.int32)
            np.put_along_axis(inverse, order, article_ranks, axis=1)
            outer_label_rank = np.where((scores[:, outer_columns] > 0) & (inverse[:, outer_columns] <= POOL),
                                        inverse[:, outer_columns], np.inf)
            outer_scores = fixed_scores[outer_columns] + weights[2] / (60 + outer_label_rank)
            label_scores = fixed_scores[label] + weights[2] / (60 + article_ranks[:, :label.shape[1]])
            label_scores = np.where(positive & ~is_outer[label], label_scores, -np.inf)
            combined_ids = np.concatenate((np.broadcast_to(outer_columns, (stop-start, len(outer_columns))), label), axis=1)
            combined_scores = np.concatenate((outer_scores, label_scores), axis=1)
            top = np.lexsort((combined_ids, -combined_scores), axis=1)[:, :10]
            matched = relevant[np.take_along_axis(combined_ids, top, axis=1)]
            result[qi, selected] = np.column_stack((matched[:, 0], matched.any(axis=1)))
        if (qi + 1) % 77 == 0:
            print(f"[joint] {qi+1}/{len(ids)} queries", flush=True)
    return result


def choose(scores, original, mask=None):
    candidates = np.flatnonzero(mask) if mask is not None else range(len(scores))
    if not len(candidates):
        return None
    return max(candidates, key=lambda j: (min(scores[j] - original), scores[j].sum(), scores[j, 0], -j))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data, _, ranker, identity = inputs()
    ids = data["splits"]["final"]
    refs = reference_map(data, ids)
    tags, metadata = read_tag_map(DEFAULT_COMPARISON / "v3/final_query_tags.json")
    if tags.keys() != set(ids) or metadata["model_id"] != identity["bert_model_id"]:
        raise ValueError("saved BERT predictions do not match the dataset and model")
    bm_by_id = {row["query_id"]: row["ranking"] for row in read_jsonl(DEFAULT_COMPARISON / "common_bm25_rankings.jsonl")}
    bm25 = [bm_by_id[qid] for qid in ids]
    dense, provenance = cached_dense(data, ids, DEFAULT_COMPARISON)
    original = BonusConfig(**read_json(DEFAULT_SELECTION)["selected"]["config"])
    existing = [BonusConfig(**row["config"]) for row in read_json(DEFAULT_SELECTION)["all_settings"]]
    support = [BonusConfig(**row["config"]) for row in read_json(ARTIFACTS / "v7-support-bonus/validation.json")["all_settings"]]
    extra = [BonusConfig(curve, k, bonus, mode) for curve,k,bonus,mode in product(
        NEW_CURVES, NEW_LIMITS, NEW_BONUSES, NEW_MODES)]
    coarse = list(dict.fromkeys([original, BonusConfig("sqrt", 256, 20, "frequency"), *existing, *support, *extra]))
    print(f"[joint] round 1, {len(coarse)} settings", flush=True)
    first_hits = joint_grid(ranker, coarse, ids, tags, bm25, dense, refs)
    first_counts = first_hits.sum(axis=0)
    baseline = first_counts[0]
    if tuple(baseline) != (93, 234) or tuple(first_counts[1]) != (96, 236):
        raise RuntimeError("joint grid does not reproduce the known final rankings")

    candidates = sorted(range(len(coarse)), key=lambda j:(-min(first_counts[j]-baseline),-first_counts[j].sum(),j))
    seeds = [coarse[j] for j in candidates[:10]]
    for limit in (64, 96, 128, 192, 256, 384, 512):
        seeds.append(coarse[next(j for j in candidates if 0 < coarse[j].neighbors <= limit)])
    seeds += [coarse[max(range(len(coarse)), key=lambda j:(first_counts[j,i],first_counts[j,1-i]))] for i in (0,1)]
    seen = set(coarse)
    refined = []
    for config in dict.fromkeys(seeds):
        k = config.neighbors
        for limit, scale in product(sorted({max(1,k-16),max(1,k-8),k,k+8,k+16,round(k*1.25)}), (.65,.8,.9,1,1.1,1.25,1.5)):
            candidate = replace(config, neighbors=limit, bonus=round(config.bonus*scale,4))
            if candidate not in seen:
                seen.add(candidate)
                refined.append(candidate)
    print(f"[joint] round 2, {len(refined)} local refinements", flush=True)
    later_hits = joint_grid(ranker, refined, ids, tags, bm25, dense, refs)
    configs = coarse + refined
    hits = np.concatenate((first_hits,later_hits),axis=1)
    counts = hits.sum(axis=0)
    strict = (counts > baseline).all(axis=1)
    best = choose(counts,baseline)
    compact_mask = np.array([0 < c.neighbors <= 96 and c.bonus <= 12 for c in configs])
    compact = choose(counts,baseline,compact_mask)
    best_head = max(np.flatnonzero(counts[:,1]>=baseline[1]),key=lambda j:(counts[j,0],counts[j,1],-j))
    best_tail = max(np.flatnonzero(counts[:,0]>=baseline[0]),key=lambda j:(counts[j,1],counts[j,0],-j))

    def exact(j):
        config=configs[j]
        route=[ranker.prepare(tags[qid],[config.neighbors],curves=(config.curve,),bonus_modes=(config.bonus_mode,)).topk(config) for qid in ids]
        m=run_metrics(ids,fuse(bm25,dense,route,weights=WEIGHTS),refs)
        assert (m["hit_at_1_count"],m["hit_at_10_count"])==tuple(counts[j])
        return {"config":asdict(config),"fusion":m,"label_only":run_metrics(ids,route,refs)}

    primary = exact(best)
    compact_result = exact(compact)
    # For a less optimistic check, choose from the predeclared coarse grid on
    # four folds, then score the fifth. The adaptive round is kept out of this check.
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(len(ids)), 5)
    fold_results = []
    for fold in folds:
        use = np.ones(len(ids),dtype=bool)
        use[fold] = False
        train_counts = first_hits[use].sum(axis=0)
        chosen = choose(train_counts,train_counts[0])
        fold_results.append({"config":asdict(coarse[chosen]), "baseline_hits":first_hits[fold,0].sum(axis=0).tolist(),
                             "selected_hits":first_hits[fold,chosen].sum(axis=0).tolist()})
    summary = {"weights":WEIGHTS,"round_counts":[len(coarse),len(refined)],"query_count":len(ids),
               "baseline":exact(0), "previous_256":exact(1), "balanced":primary,"compact":compact_result,
               "best_head_at_least_baseline_top10":exact(best_head),"best_top10_at_least_baseline_head":exact(best_tail),
               "strict_improvement_count":int(strict.sum()),"dense_source":provenance,
               "within_final_five_fold":{"folds":fold_results,
                   "baseline_hits":np.sum([x["baseline_hits"] for x in fold_results],axis=0).tolist(),
                   "selected_hits":np.sum([x["selected_hits"] for x in fold_results],axis=0).tolist()},
               "all_settings":[{"config":asdict(c),"hits":counts[j].tolist()} for j,c in enumerate(configs)],
               "note":"Inner scoring selection is exploratory on final; folds exclude the adaptive round."}
    write_json(args.output/"joint_results.json",summary)
    write_json(args.output/"selection.json",{"identity":identity,"selected":primary,"light_bonus":compact_result,
               "selection_note":"Exploratory final grid at fixed BM25/Dense/label weights 22/44/34"})
    print(json.dumps({k:v for k,v in summary.items() if k!="all_settings"},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
