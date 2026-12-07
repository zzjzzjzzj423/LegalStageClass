"""Extend the archived four-domain directories to five under the same cap."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from candidate_coverage import RECORD, frozen_run, read_json
from data.processed.prepare_stard import load_dataset
from legal_stage_class.navigation import LocalBgeNavigator
from legal_stage_class.util import write_json


def summarize(rows, key):
    return {
        "mean_files": mean(len(row[key]["file_ids"]) for row in rows),
        "mean_articles": mean(row[key]["articles"] for row in rows),
        "coverage": mean(len(row[key]["covered_gold"]) / row["gold_count"] for row in rows),
        "covered_pairs": sum(len(row[key]["covered_gold"]) for row in rows),
        "zero_queries": sum(not row[key]["covered_gold"] for row in rows),
        "complete_queries": sum(len(row[key]["covered_gold"]) == row["gold_count"] for row in rows),
    }


def main():
    ids = read_json(Path("configs/stard_final_308_v6.json"))["query_ids"]
    build = read_json(RECORD / "corpus-build.json")
    dataset = load_dataset(Path("data/processed/stard") / build["dataset_hash"])
    archived = frozen_run("baseline_hybrid", ids, build)
    navigator = LocalBgeNavigator(Path("data/processed/file_domains.jsonl"), build["model"], dataset["laws"])

    gold = defaultdict(set)
    for row in dataset["qrels"]:
        if row["relevance"] > 0:
            gold[row["query_id"]].add(row["article_id"])
    assert len(ids) == 308 and sum(len(gold[q]) for q in ids) == 512
    law_articles = {}
    by_domain = defaultdict(list)
    for law in navigator.laws:
        law_articles[law["law_id"]] = set(law["article_ids"])
        for domain in law["domain_ids"]:
            by_domain[domain].append(law)

    rows = []
    title_ranked_queries = 0
    for row in archived:
        q = row["query_id"]
        route = row["domain_route"]
        files = set(route["candidate_law_ids"])
        assert len(files) == route["file_count"] <= 255
        ranked_domains = [item["domain_id"] for item in route["ranked_domains"]]
        remaining = 255 - len(files)
        added = []
        if remaining:
            initial = {law["law_id"] for domain in ranked_domains[:4] for law in by_domain[domain]}
            assert initial == files, q
            new_laws = [law for law in by_domain[ranked_domains[4]] if law["law_id"] not in files]
            if len(new_laws) <= remaining:
                added = [law["law_id"] for law in new_laws]
            else:
                added = [law for law, _ in navigator.rank_titles(row["query"], new_laws)[:remaining]]
                title_ranked_queries += 1

        articles = set().union(*(law_articles[law] for law in files))
        extended = articles.union(*(law_articles[law] for law in added))
        assert len(articles) == row["allowed_article_count"]
        assert len(files) + len(added) <= 255
        rows.append({
            "query_id": q,
            "gold_count": len(gold[q]),
            "fifth_domain": ranked_domains[4],
            "added_file_ids": added,
            "top4": {"file_ids": sorted(files), "articles": len(articles), "covered_gold": sorted(articles & gold[q])},
            "top5": {"file_ids": sorted(files.union(added)), "articles": len(extended), "covered_gold": sorted(extended & gold[q])},
        })

    summary = {
        "query_count": len(rows),
        "top4": summarize(rows, "top4"),
        "top5": summarize(rows, "top5"),
        "queries_with_added_files": sum(bool(row["added_file_ids"]) for row in rows),
        "queries_with_added_gold": sum(len(row["top5"]["covered_gold"]) > len(row["top4"]["covered_gold"]) for row in rows),
        "queries_with_title_trimming_in_fifth_domain": title_ranked_queries,
    }
    write_json(RECORD / "domain-width-coverage.json", {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
