# STARD data

The upstream [STARD dataset](https://github.com/oneal2000/STARD) provides the questions, candidate articles and relevance judgments. Download the two source files from the repository root. The commands below use a POSIX shell.

```sh
mkdir -p data/raw/STARD
curl -fL https://raw.githubusercontent.com/oneal2000/STARD/main/data/corpus.jsonl -o data/raw/STARD/corpus.jsonl
curl -fL https://raw.githubusercontent.com/oneal2000/STARD/main/data/queries.json -o data/raw/STARD/queries.json
python -m pip install -e .
python -m legal_stage_class data prepare --raw-root data/raw/STARD
```

| Source | SHA-256 used in the report |
| --- | --- |
| corpus.jsonl | 15c77a1333d947ec88cf4cb4c99d70dafd946ec91d35f2bbc77824817c7f7fa4 |
| queries.json | e64dcdbda5d2b734a7242253620dcf5e8325a3d726f0ca0a86e9b3664b8ba644 |

The prepared dataset directory is named `d2bc0bf33155184c150c400cf1b29e03230e0dfc5c0a098dac5fdb3a59020482`. It contains normalized queries, corpus, relevance judgments, split IDs and a document catalog. Of 1,543 questions, the [final set](../configs/stard_final_308_v6.json) contains 308 with 512 relevant question–article pairs.

## Document groups and domain labels

[Preparation](processed/prepare_stard.py) strips the final article number from each title to group 55,348 articles into 1,258 documents. The [classifier](processed/classify_domains.py) assigns documents to one or more of 22 domains in eight categories using title keywords and explicit overrides. All articles in a document inherit its labels. A document group can be a statute, regulation or judicial interpretation.

The [domain assignments](processed/file_domains.jsonl) ship with the code. Run `python data/processed/classify_domains.py` to rebuild them and the [coverage audit](processed/domain-audit.md) from the two raw files. The audit measures the coverage possible when the relevant articles are known. Query-based routing is evaluated separately in the [experiment results](../docs/Group27_results.md). Source law names, query fields, label vocabularies and model input text retain their original Chinese.
