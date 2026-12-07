"""Offline exploratory dense benchmark; does not change production experiment arms."""
from pathlib import Path
import hashlib
import json
import os
import random
import sys
import time

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from data.processed.classify_domains import DEFINITIONS
from data.processed.prepare_stard import load_stard_corpus
from legal_stage_class.metrics import score_query

MODEL = 'BAAI/bge-small-zh-v1.5'
REVISION = '7999e1d3359715c523056ef9478215996d62a620'
OUT = ROOT / 'artifacts/domain_pilot'
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
model = AutoModel.from_pretrained(MODEL, revision=REVISION, local_files_only=True).cuda().eval()


def encode(texts):
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors='pt').to('cuda')
    with torch.inference_mode():
        vectors = model(**inputs).last_hidden_state[:, 0]
        vectors = torch.nn.functional.normalize(vectors, dim=1)
    return vectors.cpu().numpy().astype('float32')


def main():
    corpus = load_stard_corpus(ROOT / 'data/raw/STARD/corpus.jsonl')
    texts = []
    article_index = {}
    for i, row in enumerate(corpus):
        texts.append(row['name'] + ' ' + row['content'])
        article_index[row['article_id']] = i
    identity = hashlib.sha256(('bge-small-zh-v1.5:7999e1:cls:fp32:512:' + json.dumps(texts, ensure_ascii=False)).encode()).hexdigest()
    cache = ROOT / '.cache/legal-stage-class/domain-pilot'
    cache.mkdir(parents=True, exist_ok=True)
    vector_file = cache / (identity + '.npy')
    build_start = time.perf_counter()
    reused = vector_file.exists()
    if reused:
        vectors = np.load(vector_file)
    else:
        batches = []
        for start in range(0, len(texts), 32):
            batches.append(encode(texts[start:start + 32]))
            if start % 1024 == 0:
                print('EMBED', start, '/', len(texts), 'seconds', round(time.perf_counter() - build_start), flush=True)
        vectors = np.concatenate(batches)
        np.save(vector_file, vectors)
    build_seconds = time.perf_counter() - build_start
    pool = json.loads((ROOT / 'configs/stard_tune_train_600_v1.json').read_text(encoding='utf-8'))['query_ids']
    ids = random.Random(20261108).sample(pool, 200)
    raw = json.loads((ROOT / 'data/raw/STARD/queries.json').read_text(encoding='utf-8'))
    queries = {}
    for row in raw:
        queries[str(row['query_id'])] = row
    domain_ids = []
    domain_texts = []
    domain_articles = {}
    for domain_id, _, name, keywords in DEFINITIONS:
        domain_ids.append(domain_id)
        # Existing name-based rules, without adding information from benchmark answers.
        domain_texts.append(name + '。相关内容：' + keywords.replace('|', '、'))
        domain_articles[domain_id] = set()
    for line in (ROOT / 'data/processed/file_domains.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        for domain_id in row['domain_ids']:
            for article_id in row['article_ids']:
                domain_articles[domain_id].add(article_index[article_id])
    domain_vectors = encode(domain_texts)
    # Indexed vectors are resident in RAM; use the same exact CPU cosine backend for all arms.
    all_indices = np.arange(len(corpus))
    depths = [1, 5, 10, 20, 50, 100, 200, 500, 1000]
    rows = []
    instruction = '为这个句子生成表示以用于检索相关文章：'
    encode([instruction + queries[ids[0]]['问题']])
    for number, query_id in enumerate(ids):
        query = queries[query_id]
        gold = set()
        for article_id in query['match_id']:
            gold.add(article_index[str(article_id)])
        start = time.perf_counter()
        qvec = encode([instruction + query['问题']])[0]
        embedding_ms = (time.perf_counter() - start) * 1000
        for arm, count in [('full', 0), ('domain_top1', 1), ('domain_top2', 2)]:
            timings = []
            for repeat in range(6):
                start = time.perf_counter()
                selected = []
                indices = all_indices
                if count:
                    domain_scores = domain_vectors @ qvec
                    selected = np.argsort(-domain_scores, kind='stable')[:count].tolist()
                    allowed = set()
                    for index in selected:
                        allowed.update(domain_articles[domain_ids[index]])
                    indices = np.array(sorted(allowed), dtype=np.int64)
                    local_vectors = vectors[indices]
                else:
                    local_vectors = vectors
                scores = local_vectors @ qvec
                # Same backend and stable ranking, measured through Top-1000 for every arm.
                order = np.argsort(-scores, kind='stable')[:1000]
                ranking = indices[order].tolist()
                elapsed = (time.perf_counter() - start) * 1000
                if repeat:
                    timings.append(elapsed)
            allowed_set = set(indices.tolist())
            retained = len(gold & allowed_set) / len(gold)
            record = {'query_id': query_id, 'query': query['问题'], 'arm': arm,
                      'selected_domains': [], 'candidate_count': len(indices),
                      'retention': retained, 'all_gold_retained': retained == 1,
                      'query_embedding_ms': embedding_ms, 'search_ms': float(np.median(timings)),
                      'gold_ranks': [], 'recalls': {}}
            for index in selected:
                record['selected_domains'].append(domain_ids[index])
            for article in sorted(gold):
                record['gold_ranks'].append(ranking.index(article) + 1 if article in ranking else None)
            for depth in depths:
                record['recalls'][str(depth)] = len(gold & set(ranking[:depth])) / len(gold)
            record.update(score_query(ranking, gold))
            rows.append(record)
        if number % 20 == 0:
            print('QUERY', number, '/', len(ids), flush=True)
    summaries = {}
    for arm in ['full', 'domain_top1', 'domain_top2']:
        group = []
        for row in rows:
            if row['arm'] == arm:
                group.append(row)
        summary = {}
        for key in ['candidate_count', 'retention', 'all_gold_retained', 'ndcg_at_10', 'hit_at_1']:
            summary[key] = float(np.mean([row[key] for row in group]))
        summary['recalls'] = {}
        for depth in depths:
            summary['recalls'][str(depth)] = float(np.mean([row['recalls'][str(depth)] for row in group]))
        for key in ['search_ms', 'query_embedding_ms']:
            summary[key + '_p50'] = float(np.median([row[key] for row in group]))
            summary[key + '_p95'] = float(np.percentile([row[key] for row in group], 95))
        e2e = []
        for row in group:
            e2e.append(row['search_ms'] + row['query_embedding_ms'])
        summary['e2e_ms_p50'] = float(np.median(e2e))
        summary['e2e_ms_p95'] = float(np.percentile(e2e, 95))
        summaries[arm] = summary
    result = {'model': str(MODEL), 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
              'numpy': np.__version__, 'seed': 20261108, 'query_ids': ids,
              'vector_identity': identity, 'vectors_reused': reused, 'index_build_seconds': build_seconds,
              'domain_texts': domain_texts, 'summaries': summaries}
    (OUT / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    with (OUT / 'per_query.jsonl').open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)


def catalog_stats():
    """Measure file-title input size for the exact existing 200-query pilot."""
    pilot = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
    files = []
    for line in (ROOT / 'data/processed/file_domains.jsonl').read_text(encoding='utf-8').splitlines():
        files.append(json.loads(line))
    queries = {}
    for row in json.loads((ROOT / 'data/raw/STARD/queries.json').read_text(encoding='utf-8')):
        queries[str(row['query_id'])] = row
    texts = []
    for query_id in pilot['query_ids']:
        texts.append('为这个句子生成表示以用于检索相关文章：' + queries[query_id]['问题'])
    query_vectors = encode(texts)
    domain_vectors = encode(pilot['domain_texts'])
    rows = []
    for query_id, vector in zip(pilot['query_ids'], query_vectors):
        order = np.argsort(-(domain_vectors @ vector), kind='stable').tolist()
        for count in [2, 3, 4, 5]:
            selected = set()
            for index in order[:count]:
                selected.add(DEFINITIONS[index][0])
            names = []
            articles = set()
            for file in files:
                if selected.intersection(file['domain_ids']):
                    names.append(file['canonical_law_name'])
                    articles.update(file['article_ids'])
            gold = set()
            for article_id in queries[query_id]['match_id']:
                gold.add(str(article_id))
            rows.append({'query_id': query_id, 'top_domains': count,
                         'domains': sorted(selected), 'file_count': len(names),
                         'title_chars': sum(len(name) for name in names),
                         'candidate_articles': len(articles),
                         'retention': len(gold & articles) / len(gold),
                         'all_gold_retained': gold.issubset(articles)})
    # Verify batched encoding gives the same Top-2 route as the original single-query run.
    previous = {}
    for line in (OUT / 'per_query.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['arm'] == 'domain_top2':
            previous[row['query_id']] = set(row['selected_domains'])
    for row in rows:
        if row['top_domains'] == 2:
            assert set(row['domains']) == previous[row['query_id']]
    summaries = {}
    for count in [2, 3, 4, 5]:
        group = []
        for row in rows:
            if row['top_domains'] == count:
                group.append(row)
        summary = {}
        for key in ['file_count', 'title_chars', 'candidate_articles']:
            values = []
            for row in group:
                values.append(row[key])
            summary[key] = {'mean': float(np.mean(values)), 'p50': float(np.median(values)),
                            'p95': float(np.percentile(values, 95)), 'min': min(values), 'max': max(values)}
        summary['retention'] = float(np.mean([row['retention'] for row in group]))
        summary['all_gold_retained'] = sum(row['all_gold_retained'] for row in group)
        summaries[str(count)] = summary
    result = {'query_count': len(texts), 'summaries': summaries, 'per_query': rows}
    (OUT / 'catalog_stats.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)


def shortlist_stats():
    """Offline L sweep with local BGE-small, exact BM25/Dense/RRF, no paid API."""
    from legal_stage_class.retrieval import BM25, rrf
    from legal_stage_class.jev_cache import POST_CHOICE_INSTRUCTIONS
    from transformers import logging
    logging.set_verbosity_error()
    pilot = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
    vectors = np.load(ROOT / '.cache/legal-stage-class/domain-pilot' / (pilot['vector_identity'] + '.npy'))
    corpus = load_stard_corpus(ROOT / 'data/raw/STARD/corpus.jsonl')
    assert len(vectors) == len(corpus)
    index = {}
    for i, row in enumerate(corpus):
        index[row['article_id']] = i
    files = []
    for line in (ROOT / 'data/processed/file_domains.jsonl').read_text(encoding='utf-8').splitlines():
        files.append(json.loads(line))
    names = [file['canonical_law_name'] for file in files]
    file_vectors = encode(names)
    queries = {}
    for row in json.loads((ROOT / 'data/raw/STARD/queries.json').read_text(encoding='utf-8')):
        queries[str(row['query_id'])] = row
    qtexts = []
    for qid in pilot['query_ids']:
        qtexts.append('为这个句子生成表示以用于检索相关文章：' + queries[qid]['问题'])
    qvectors = encode(qtexts)
    domain_vectors = encode(pilot['domain_texts'])
    bm25 = BM25(corpus)
    depths = [10, 20, 30, 50, 80, 100, 150, 200, 255]
    records = []
    for number, (qid, qvec) in enumerate(zip(pilot['query_ids'], qvectors)):
        query = queries[qid]
        order = np.argsort(-(domain_vectors @ qvec), kind='stable').tolist()
        width = 4
        while True:
            domains = set()
            for i in order[:width]:
                domains.add(DEFINITIONS[i][0])
            allowed_files = []
            for i, file in enumerate(files):
                if domains.intersection(file['domain_ids']):
                    allowed_files.append(i)
            if len(allowed_files) <= 255:
                break
            width -= 1
        file_scores = file_vectors[allowed_files] @ qvec
        local_order = np.argsort(-file_scores, kind='stable')[:2]
        selected = []
        allowed_articles = set()
        for i in local_order:
            file = files[allowed_files[int(i)]]
            selected.append(file['law_id'])
            allowed_articles.update(file['article_ids'])
        indices = sorted(index[aid] for aid in allowed_articles)
        dense_scores = vectors[indices] @ qvec
        dense = []
        for i, score in zip(indices, dense_scores):
            dense.append((corpus[i]['article_id'], float(score)))
        dense.sort(key=lambda pair: (-pair[1], pair[0]))
        sparse = bm25.topk(query['问题'], 1000, allowed_articles)
        fused = rrf([sparse, dense[:1000]], 255, 60)
        gold = set(str(aid) for aid in query['match_id'])
        for depth in depths:
            ranking = [pair[0] for pair in fused[:depth]]
            criteria = {}
            for aid in ranking:
                article = corpus[index[aid]]
                criteria['a_' + aid] = article['name'] + '\n' + article['content']
            payload = {'model': 'jev-1.14.0', 'state': {'query': query['问题']},
                       'questions': {'rerank': {'type': 'choice', 'instructions': POST_CHOICE_INSTRUCTIONS,
                                                'criteria': criteria}}}
            serialized = json.dumps(payload, ensure_ascii=False)
            hits = len(gold.intersection(ranking))
            records.append({'query_id': qid, 'L': depth, 'actual_candidates': len(ranking),
                            'domain_count': width, 'selected_files': selected,
                            'file_retention': len(gold & allowed_articles) / len(gold),
                            'recall': hits / len(gold), 'hit': hits > 0,
                            'all_gold_present': hits == len(gold),
                            'local_bge_tokens': len(tokenizer.encode(serialized, add_special_tokens=False, truncation=False)),
                            'input_chars': len(serialized), 'utf8_bytes': len(serialized.encode('utf-8')),
                            'ranking': ranking})
        if number % 20 == 0:
            print('SHORTLIST', number, '/', len(qvectors), flush=True)
    summaries = {}
    for depth in depths:
        group = [row for row in records if row['L'] == depth]
        summary = {}
        for key in ['recall', 'hit', 'all_gold_present', 'file_retention', 'actual_candidates']:
            summary[key] = float(np.mean([row[key] for row in group]))
        for key in ['local_bge_tokens', 'input_chars', 'utf8_bytes']:
            values = [row[key] for row in group]
            summary[key] = {'mean': float(np.mean(values)), 'p50': float(np.median(values)),
                            'p95': float(np.percentile(values, 95)), 'max': max(values)}
        summary['proxy_over_32000'] = sum(row['local_bge_tokens'] > 32000 for row in group)
        summaries[str(depth)] = summary
    result = {'query_ids': pilot['query_ids'], 'local_model': str(MODEL),
              'note': 'Local BGE-small replaces production BGE-M3 for this offline pilot; token counts are BGE estimates, not Jev usage; no Jev reranking performed.',
              'summaries': summaries, 'per_query': records}
    (OUT / 'shortlist_stats.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    if '--catalog-stats' in sys.argv:
        catalog_stats()
    elif '--shortlist-stats' in sys.argv:
        shortlist_stats()
    else:
        main()
