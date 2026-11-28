"""Rank statutes by direct query labels and reference IDs from similar training queries."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite, log1p, sqrt

import numpy as np


CURVES = ("sqrt", "linear", "power-1.5", "square", "step-0.25", "step-0.5", "step-2", "cap-2")
BONUS_MODES = ("binary", "frequency", "overlap-vote", "gated-vote")
SUPPORT_MODES = ("support", "sqrt-support", "gated-support")
EXPERIMENT_BONUS_MODES = (
    "frequency-lift", "overlap-lift", "sharp-overlap", "square-frequency",
    "frequency-agree", "vote-agree", "frequency-repeat",
)


@dataclass(frozen=True)
class BonusConfig:
    curve: str = "linear"
    neighbors: int = 0
    bonus: float = 0.0
    bonus_mode: str = "binary"


def overlap_score(counts: np.ndarray, curve: str) -> np.ndarray:
    if curve == "linear":
        return counts
    if curve == "sqrt":
        return np.sqrt(counts)
    if curve == "power-1.5":
        return counts ** 1.5
    if curve == "square":
        return counts ** 2
    if curve == "log":
        return np.log2(1 + counts)
    kind, separator, value = curve.partition("-")
    if separator and kind in {"power", "cap", "step"}:
        parameter = float(value)
        if not isfinite(parameter) or parameter <= 0:
            raise ValueError(f"overlap scoring curve needs a positive parameter: {curve}")
        if kind == "power":
            return counts ** parameter
        if kind == "cap":
            return np.minimum(counts, parameter)
        return np.where(counts > 0, 1 + parameter * (counts - 1), 0.0)
    raise ValueError(f"unknown overlap scoring curve: {curve}")


@dataclass
class QueryScores:
    article_ids: list[str]
    overlaps: np.ndarray
    neighbor_matches: list[tuple[str, int]]
    bonuses: dict[tuple[int, str], np.ndarray]
    rarity_overlaps: np.ndarray | None = None
    weighted_overlaps: dict[str, np.ndarray] | None = None

    def direct_score(self, curve: str) -> np.ndarray:
        source, separator, shape = curve.partition(":")
        if separator:
            if self.weighted_overlaps is None or source not in self.weighted_overlaps:
                raise ValueError(f"prepare the query with direct label weights for {source}")
            return overlap_score(self.weighted_overlaps[source], shape)
        if curve.startswith("rarity-"):
            if self.rarity_overlaps is None:
                raise ValueError("prepare the query with its rarity-weighted curve")
            return overlap_score(self.rarity_overlaps, curve.removeprefix("rarity-"))
        return overlap_score(self.overlaps, curve)

    def scores(self, config: BonusConfig) -> np.ndarray:
        direct = self.direct_score(config.curve)
        if config.neighbors == 0 or config.bonus == 0:
            return direct
        return direct + config.bonus * self.bonuses[config.neighbors, config.bonus_mode]

    def topk(self, config: BonusConfig, k: int = 1000) -> list[tuple[str, float]]:
        scores = self.scores(config)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.article_ids[i], float(scores[i])) for i in order if scores[i] > 0]


class ReferenceBonusRanker:
    def __init__(self, article_tags: dict[str, set[str]], train_tags: dict[str, set[str]],
                 references: dict[str, set[str]]):
        if train_tags.keys() != references.keys() or any(not refs for refs in references.values()):
            raise ValueError("each training query needs a reference article")
        if any(not refs <= article_tags.keys() for refs in references.values()):
            raise ValueError("training references must belong to the article corpus")
        self.article_postings = self._postings(article_tags)
        self.train_postings = self._postings(train_tags)
        self.references = {qid: sorted(articles) for qid, articles in references.items()}
        self.reference_frequency = Counter(aid for articles in references.values() for aid in articles)
        self.rarity = {tag: min(1.8, max(.25, log1p((len(article_tags) + 1) / (len(aids) + 1)) / 5))
                       for tag, aids in self.article_postings.items()}

    @staticmethod
    def _postings(tags_by_id: dict[str, set[str]]) -> dict[str, list[str]]:
        postings = defaultdict(list)
        for row_id, tags in tags_by_id.items():
            for tag in tags:
                postings[tag].append(row_id)
        return postings

    def prepare(self, tags: set[str], neighbor_counts: list[int], *, pool: int = 1000,
                extra_candidates: tuple[str, ...] = (), curves: tuple[str, ...] = (),
                bonus_modes: tuple[str, ...] = (),
                direct_label_weights: dict[str, dict[str, float]] | None = None,
                allowed_ids: set[str] | None = None) -> QueryScores:
        def articles_for(tag: str):
            postings = self.article_postings.get(tag, ())
            return postings if allowed_ids is None else (aid for aid in postings if aid in allowed_ids)

        overlap = Counter(aid for tag in tags for aid in articles_for(tag))
        matches = Counter(qid for tag in tags for qid in self.train_postings.get(tag, ()))
        ordered = sorted(matches.items(), key=lambda item: (-item[1], item[0]))
        neighbors = ordered[:max(neighbor_counts, default=0)]
        # Strictly increasing curves share the first prefix. Capping at two
        # introduces additional ties and needs its own prefix.
        direct_prefix = sorted(overlap, key=lambda aid: (-overlap[aid], aid))[:pool]
        capped_prefix = sorted(overlap, key=lambda aid: (-min(overlap[aid], 2), aid))[:pool]
        other_prefix = set()
        for curve in set(curves) - {"cap-2"}:
            if curve.startswith("cap-"):
                cap = float(curve.removeprefix("cap-"))
                other_prefix.update(sorted(overlap, key=lambda aid: (-min(overlap[aid], cap), aid))[:pool])
        rarity = None
        rarity_curves = {curve.removeprefix("rarity-") for curve in curves if curve.startswith("rarity-")}
        if rarity_curves:
            rarity = Counter()
            for tag in sorted(tags):
                for aid in articles_for(tag):
                    rarity[aid] += self.rarity[tag]
            for curve in rarity_curves:
                cap = float(curve.removeprefix("cap-")) if curve.startswith("cap-") else float("inf")
                other_prefix.update(sorted(rarity, key=lambda aid: (-min(rarity[aid], cap), aid))[:pool])
        weighted = {}
        for curve in set(curves):
            source, separator, shape = curve.partition(":")
            if not separator:
                continue
            if source not in weighted:
                if direct_label_weights is None or source not in direct_label_weights:
                    raise ValueError(f"missing direct label weights for {source}")
                totals = Counter()
                for tag, weight in sorted(direct_label_weights[source].items()):
                    if weight > 0:
                        for aid in articles_for(tag):
                            totals[aid] += weight
                weighted[source] = totals
            totals = weighted[source]
            cap = float(shape.removeprefix("cap-")) if shape.startswith("cap-") else float("inf")
            other_prefix.update(sorted(totals, key=lambda aid: (-min(totals[aid], cap), aid))[:pool])
        reference_ids = {aid for qid, _ in neighbors for aid in self.references[qid]}
        ids = sorted(set(direct_prefix) | set(capped_prefix) | other_prefix | reference_ids | set(extra_candidates))
        index = {aid: i for i, aid in enumerate(ids)}
        direct_counts = np.array([overlap[aid] for aid in ids], dtype=np.float64)
        bonuses = {}
        strongest = ordered[0][1] if ordered else 0
        ties = sum(shared == strongest for _, shared in ordered)
        frequency = np.zeros(len(ids))
        vote = np.zeros(len(ids))
        support_votes = np.zeros(len(ids))
        total_support = 0.0
        new_modes = set(bonus_modes) & set(EXPERIMENT_BONUS_MODES)
        repeat_modes = {}
        for mode in bonus_modes:
            if mode.startswith(("frequency-repeat-", "vote-repeat-")):
                discount = float(mode.rsplit("-", 1)[1])
                if not 0 <= discount <= 1:
                    raise ValueError(f"invalid single-reference discount: {mode}")
                repeat_modes[mode] = discount
        sharp_vote = np.zeros(len(ids)) if "sharp-overlap" in new_modes else None
        lift_penalty = np.sqrt([self.reference_frequency[aid] + 2 for aid in ids]) if new_modes & {"frequency-lift", "overlap-lift"} else None
        processed = 0
        for limit in sorted(set(neighbor_counts) - {0}):
            selected = neighbors[processed:limit]
            for qid, shared in selected:
                refs = self.references[qid]
                columns = [index[aid] for aid in refs]
                frequency[columns] += 1
                vote[columns] += shared / sqrt(len(refs))
                if sharp_vote is not None:
                    sharp_vote[columns] += shared ** 2 / sqrt(len(refs))
                mass = shared / strongest
                support_votes[columns] += mass / len(refs)
                total_support += mass
            processed += len(selected)
            bonuses[limit, "binary"] = (frequency > 0).astype(np.float64)
            bonuses[limit, "frequency"] = frequency / max(frequency.max(initial=0), 1.0)
            normal_vote = vote / max(vote.max(initial=0), 1e-12)
            bonuses[limit, "overlap-vote"] = normal_vote
            confidence = min(strongest / 3, 1) * sqrt(min(1, limit / max(ties, 1)))
            bonuses[limit, "gated-vote"] = confidence * normal_vote
            # Normalize against all available vote mass. Two prior votes keep
            # a single supporting neighbor from producing maximum confidence.
            support = support_votes / (total_support + 2.0)
            bonuses[limit, "support"] = support
            bonuses[limit, "sqrt-support"] = np.sqrt(support)
            bonuses[limit, "gated-support"] = confidence * support
            if lift_penalty is not None:
                for name, values in (("frequency-lift", frequency), ("overlap-lift", vote)):
                    if name in new_modes:
                        lift = values / lift_penalty
                        bonuses[limit, name] = lift / max(lift.max(initial=0), 1e-12)
            if sharp_vote is not None:
                bonuses[limit, "sharp-overlap"] = sharp_vote / max(sharp_vote.max(initial=0), 1e-12)
            if "square-frequency" in new_modes:
                bonuses[limit, "square-frequency"] = bonuses[limit, "frequency"] ** 2
            if "frequency-agree" in new_modes:
                bonuses[limit, "frequency-agree"] = bonuses[limit, "frequency"] * np.where(direct_counts > 0, 1.0, .25)
            if "vote-agree" in new_modes:
                bonuses[limit, "vote-agree"] = normal_vote * np.where(direct_counts > 0, 1.0, .25)
            if "frequency-repeat" in new_modes:
                bonuses[limit, "frequency-repeat"] = bonuses[limit, "frequency"] * np.where(frequency >= 2, 1.0, .35)
            for mode, discount in repeat_modes.items():
                base = normal_vote if mode.startswith("vote-") else bonuses[limit, "frequency"]
                bonuses[limit, mode] = base * np.where(frequency >= 2, 1.0, discount)
        rarity_counts = np.array([rarity[aid] for aid in ids], dtype=np.float64) if rarity is not None else None
        weighted_counts = {key: np.array([totals[aid] for aid in ids], dtype=np.float64)
                           for key, totals in weighted.items()}
        if allowed_ids is not None:
            # Preserve v7's vote normalization over all neighbor references,
            # but only eligible articles can enter the label ranking.
            keep = np.array([aid in allowed_ids for aid in ids], dtype=bool)
            ids = [aid for aid, eligible in zip(ids, keep, strict=True) if eligible]
            direct_counts = direct_counts[keep]
            bonuses = {key: values[keep] for key, values in bonuses.items()}
            if rarity_counts is not None:
                rarity_counts = rarity_counts[keep]
            weighted_counts = {key: values[keep] for key, values in weighted_counts.items()}
        return QueryScores(ids, direct_counts, neighbors, bonuses, rarity_counts, weighted_counts)
