# Running the retrieval experiments

Start at the repository root with Python 3.11 or later. Follow the [data guide](../data/README.md) to prepare STARD. Install the local navigation runtime and download BGE-M3 at the revision used for the report.

```sh
python -m pip install -e ".[navigation]"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', revision='5617a9f61b028005a4858fdac845db406aefb181', local_dir='models/bge-m3', allow_patterns=['config.json','pytorch_model.bin','tokenizer.json','tokenizer_config.json','sentencepiece.bpe.model','special_tokens_map.json'])"
```

The original corpus build used FP32, CLS pooling, L2 normalization and a maximum length of 512 tokens. The CLI builds and caches corpus embeddings on first use. For Jev runs, set `TYPESAFE_API_KEY` and `TYPESAFE_JEV_MODEL=jev-1.14.0` in the environment or a local `.env`. Qwen requires `SILICONFLOW_API_KEY`. Live runs depend on provider access and pricing.

```sh
python -m legal_stage_class run --dataset data/processed/stard/d2bc0bf33155184c150c400cf1b29e03230e0dfc5c0a098dac5fdb3a59020482 --query-set configs/stard_final_308_v6.json --dense-backend local --navigation-model models/bge-m3 --strategy baseline_hybrid
```

Use the same command with `jev_pre_route`, `jev_post_rerank` or `cross_encoder_rerank` for the other three arms. For a short run, replace the query-set argument with `--query-ids 1023,591,683`. Each run saves its manifest, rankings, metrics, latency and provider ledger under `artifacts/runs/<run_id>/`.

## From a paper result to its calculation

| Analysis | Source |
| --- | --- |
| Hybrid, PRE, POST quality and latency | [Offline replay](../scripts/replay_results.py) |
| Paired bootstrap differences, seed 20261110, 10,000 samples | [Run summarizer](../scripts/bge_m3_308/summarize.py) |
| Domain width and gold coverage | [Domain-width calculation](../scripts/bge_m3_308/domain_width_coverage.py) |
| PRE document count | [PRE width experiment](../scripts/bge_m3_308/pre_width_cost.py) |
| POST shortlist depth | [POST depth experiment](../scripts/bge_m3_308/post_depth_cost.py) |
| TAG and REF quality and model selection | [BERT guide](concept-tagging.md) |
| Qwen quality | [Run strategy](../src/legal_stage_class/experiment.py) and [reported values](Group27_results.md) |

The diagnostic scripts under `scripts/bge_m3_308/` read the original full run directories, cache and provider records. The compact offline replay uses only records included in this repository. The Qwen billing figure comes from the provider invoice. It cannot be derived from rankings.
