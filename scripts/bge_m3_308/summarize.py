import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from data.processed.prepare_stard import load_dataset
from legal_stage_class.jev_budget import cost_usd
from legal_stage_class.util import read_jsonl, write_json

RECORD = Path('artifacts/bge-m3-final-308-v6')
RUNS = Path('artifacts/runs')
ARMS = ('baseline_hybrid', 'jev_pre_route', 'jev_post_rerank')
QUALITY = ('ndcg_at_10', 'recall_at_10', 'hit_at_1', 'hit_at_10')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def quantiles(values):
    return {'p50': float(np.percentile(values, 50)), 'p95': float(np.percentile(values, 95))}


def coverage(stage):
    counts = [len(articles & gold[q]) for q, articles in zip(ids, stage, strict=True)]
    return {
        'mean_gold_retention': float(np.mean([count / len(gold[q]) for q, count in zip(ids, counts, strict=True)])),
        'complete_queries': sum(count == len(gold[q]) for q, count in zip(ids, counts, strict=True)),
        'zero_queries': counts.count(0),
        'gold_pairs': sum(counts),
    }


ids = read_json(Path('configs/stard_final_308_v6.json'))['query_ids']
corpus_build = read_json(RECORD / 'corpus-build.json')
dataset = load_dataset(Path('data/processed/stard') / corpus_build['dataset_hash'])
gold = defaultdict(set)
for row in dataset['qrels']:
    if row['relevance'] > 0:
        gold[row['query_id']].add(row['article_id'])
laws = {law['law_id']: set(law['article_ids']) for law in dataset['laws']}
article_law = {article: law_id for law_id, articles in laws.items() for article in articles}
by_domain = defaultdict(set)
for row in read_jsonl(Path('data/processed/file_domains.jsonl')):
    for domain_id in row['domain_ids']:
        by_domain[domain_id].update(laws[row['law_id']])

summary = {'queries': len(ids), 'gold_pairs': sum(len(gold[q]) for q in ids), 'corpus_build': corpus_build, 'arms': {}}
rankings = {}
metrics = {}
for arm in ARMS:
    path = RUNS / f'bge-m3-v6-final-{arm}'
    manifest = read_json(path / 'manifest.json')
    assert manifest['query_ids'] == ids and manifest['dataset_hash'] == corpus_build['dataset_hash']
    assert manifest['corpus_embedding_cache_key'] == corpus_build['cache_key']
    rows = read_jsonl(path / 'rankings.jsonl')
    latency = read_jsonl(path / 'latency_cost.jsonl')
    assert [row['query_id'] for row in rows] == ids == [row['query_id'] for row in latency]
    score = read_json(path / 'metrics.json')
    assert score['query_count'] == len(ids) and set(score['per_query']) == set(ids)
    hit_count = 0
    for row in rows:
        qid = row["query_id"]
        hit = any(item["article_id"] in gold[qid] for item in row["ranking"][:10])
        score["per_query"][qid]["hit_at_10"] = float(hit)
        hit_count += hit
    score["hit_at_10"] = hit_count / len(ids)
    rankings[arm] = rows
    metrics[arm] = score
    for row in rows:
        final = [rank['article_id'] for rank in row['ranking']]
        assert len(final) == len(set(final)) == min(10, row['allowed_article_count'])
    times = {}
    for field in latency[0]:
        if field.endswith('_ms'):
            times[field] = quantiles([row[field] for row in latency])
    summary['arms'][arm] = {
        'quality': {field: score[field] for field in QUALITY},
        'latency_ms': times,
        'bm25_index_ms': score['bm25_index_ms'],
        'navigation_warm_ms': score['navigation_warm_ms'],
        'jev_cache': manifest['jev_decision_cache_sources'],
    }

baseline, pre, post = (rankings[arm] for arm in ARMS)
for a, b, c in zip(baseline, pre, post, strict=True):
    assert a['domain_route']['candidate_law_ids'] == b['domain_route']['candidate_law_ids'] == c['domain_route']['candidate_law_ids']
    assert a['shortlist_article_ids'] == c['shortlist_article_ids'][:10]

initial = [set().union(*(by_domain[domain['domain_id']] for domain in row['domain_route']['ranked_domains'][:4])) for row in baseline]
directory = [set().union(*(laws[law_id] for law_id in row['domain_route']['candidate_law_ids'])) for row in baseline]
selected_files = [set(row['file_selection']['selected_law_ids']) for row in pre]
selected = [set().union(*(laws[law_id] for law_id in law_ids)) for law_ids in selected_files]
shortlist = [set(row['shortlist_article_ids']) for row in post]
summary['coverage'] = {'top4_before_cap': coverage(initial), 'domain_directory': coverage(directory), 'pre_selected_files': coverage(selected), 'post_shortlist': coverage(shortlist)}
summary['coverage']['directory_cap_zero_loss'] = sum(bool(a & gold[q]) and not bool(b & gold[q]) for q, a, b in zip(ids, initial, directory, strict=True))
summary['coverage']['pre_gold_file_retention'] = float(np.mean([
    len(actual & expected) / len(expected)
    for actual, expected in zip(selected_files, ({article_law[a] for a in gold[q]} for q in ids), strict=True)
]))
summary['coverage']['mean_directory_files'] = float(np.mean([row['domain_route']['file_count'] for row in baseline]))
summary['coverage']['mean_directory_articles'] = float(np.mean([len(articles) for articles in directory]))
summary['coverage']['mean_pre_articles'] = float(np.mean([len(articles) for articles in selected]))
summary['coverage']['pre_over_1000_queries'] = sum(len(articles) > 1000 for articles in selected)

post_final = [set(rank['article_id'] for rank in row['ranking']) for row in post]
base_final = [set(row['shortlist_article_ids']) for row in baseline]
summary['post_rank_changes'] = {
    'queries_with_gold_promoted': sum(bool((after - before) & gold[q]) for q, before, after in zip(ids, base_final, post_final, strict=True)),
    'queries_with_gold_demoted': sum(bool((before - after) & gold[q]) for q, before, after in zip(ids, base_final, post_final, strict=True)),
}

resamples = np.random.default_rng(20261110).integers(0, len(ids), size=(10000, len(ids)))
summary['paired_deltas'] = {}
for arm, control in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[1], ARMS[2])):
    results = {}
    for field in QUALITY:
        paired = np.array([metrics[arm]['per_query'][q][field] - metrics[control]['per_query'][q][field] for q in ids])
        ci = np.percentile(paired[resamples].mean(axis=1), [2.5, 97.5]).tolist()
        results[field] = {'delta': float(paired.mean()), 'ci95': ci}
    summary['paired_deltas'][f'{arm}__minus__{control}'] = results

with closing(sqlite3.connect('artifacts/jev-budget.sqlite3')) as db:
    spend = db.execute('''
        SELECT run_id, COUNT(*), COUNT(input_tokens), SUM(COALESCE(input_tokens, 0)),
               SUM(COALESCE(input_tokens, reserved_tokens))
        FROM jev_requests GROUP BY run_id ORDER BY run_id
    ''').fetchall()
summary['jev_spend'] = [
    {'run_id': run, 'attempts': attempts, 'metered': metered, 'input_tokens': tokens,
     'estimated_usd': cost_usd(tokens), 'accounted_usd': cost_usd(accounted)}
    for run, attempts, metered, tokens, accounted in spend
]
subgroups = {'single_gold_article': [], 'multiple_gold_articles': [], 'one_gold_file': [], 'two_gold_files': [], 'over_two_gold_files': []}
for q in ids:
    subgroups['single_gold_article' if len(gold[q]) == 1 else 'multiple_gold_articles'].append(q)
    files = len({article_law[article] for article in gold[q]})
    subgroup = 'one_gold_file' if files == 1 else ('two_gold_files' if files == 2 else 'over_two_gold_files')
    subgroups[subgroup].append(q)
summary['subgroups'] = {
    group: {'query_count': len(qs), 'quality': {
        arm: {field: float(np.mean([metrics[arm]['per_query'][q][field] for q in qs])) for field in QUALITY}
        for arm in ARMS
    }}
    for group, qs in subgroups.items() if qs
}

summary['example_query_ids'] = {
    'pre_zero_gold_after_file_choice': [q for q, a, b in zip(ids, directory, selected, strict=True) if a & gold[q] and not b & gold[q]],
    'post_added_gold_to_top10': [q for q, a, b in zip(ids, base_final, post_final, strict=True) if (b - a) & gold[q]],
    'post_removed_gold_from_top10': [q for q, a, b in zip(ids, base_final, post_final, strict=True) if (a - b) & gold[q]],
}

write_json(RECORD / 'summary.json', summary)
print(json.dumps({key: value for key, value in summary.items() if key != 'arms'}, ensure_ascii=False))
for arm, result in summary['arms'].items():
    print(arm, result['quality'], result['latency_ms']['query_to_final_topk_ms'])
