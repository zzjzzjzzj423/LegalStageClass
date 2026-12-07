import os
import time
from array import array
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from data.processed.prepare_stard import load_dataset
from legal_stage_class.embedding_cache import EmbeddingCache, corpus_cache_identity
from legal_stage_class.util import write_json

model_path = 'models/bge-m3'
dataset_path = Path('data/processed/stard/d2bc0bf33155184c150c400cf1b29e03230e0dfc5c0a098dac5fdb3a59020482')
dataset = load_dataset(dataset_path)
corpus = dataset['corpus']
cache = EmbeddingCache(Path('.cache/legal-stage-class'))
key, identity = corpus_cache_identity(dataset['dataset_hash'], corpus, endpoint='local://transformers', model=model_path, provider='local_bge')
print(f'PID {os.getpid()} | CUDA {torch.cuda.get_device_name(0)} | {len(corpus)} articles | cache {key}', flush=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(4)
started = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModel.from_pretrained(model_path, local_files_only=True).to('cuda').eval()
vectors = []
batch_size = 16
encode_start = time.perf_counter()
with torch.inference_mode():
    for offset in range(0, len(corpus), batch_size):
        batch = [f"{row['name']}\n{row['content']}" for row in corpus[offset:offset + batch_size]]
        tokens = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors='pt').to('cuda')
        output = model(**tokens).last_hidden_state[:, 0, :]
        for vector in torch.nn.functional.normalize(output, p=2, dim=1).cpu().tolist():
            vectors.append(array('f', vector))
        if offset % (64 * batch_size) == 0 or len(vectors) == len(corpus):
            print(f'[offline] {len(vectors)}/{len(corpus)} articles | {time.perf_counter() - encode_start:.1f}s', flush=True)
encode_seconds = time.perf_counter() - encode_start
cache.store(key, identity, vectors)
write_json(Path('artifacts/bge-m3-final-308-v6/corpus-build.json'), {
    'dataset_hash': dataset['dataset_hash'], 'model': model_path, 'revision': '5617a9f61b028005a4858fdac845db406aefb181',
    'cache_key': key, 'article_count': len(vectors), 'dimension': len(vectors[0]), 'precision': 'float32',
    'max_length': 512, 'batch_size': batch_size, 'device': torch.cuda.get_device_name(0),
    'torch_version': torch.__version__, 'encode_seconds': encode_seconds,
    'total_seconds': time.perf_counter() - started,
    'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
})
