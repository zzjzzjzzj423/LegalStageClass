# Where to Classify? Comparing Pipeline Interventions for Legal RAG Retrieval

Group 27 · MSBD 5018. Given a Chinese legal question, retrieve the ten most relevant STARD articles. The six configurations share a 308-question evaluation set. They compare document selection before retrieval, label-based scoring during retrieval, and article reranking after retrieval.

[Final report](docs/report.pdf) · [Presentation](docs/presentation.pptx) · [Proposal](proposal/Where_to_Classify_Proposal.pdf)

| To inspect | Open |
| --- | --- |
| Six main results, candidate coverage, latency, costs and ablations | [Results tables and all 200 BERT settings](docs/Group27_results.md) |
| Domain routing, retrieval and reranking | [Pipeline](docs/pipeline.md) |
| Dataset source, preparation and split | [Data guide](data/README.md) and [final question IDs](configs/stard_final_308_v6.json) |
| Recompute scores from archived rankings | [Evaluation records](docs/final_rankings.csv) and [scoring function](src/legal_stage_class/metrics.py) |
| Run the retrieval models | [Experiment commands and dependencies](docs/experiment-results.md) |
| Train the tagger or repeat the label experiments | [BERT experiments](docs/concept-tagging.md) |

## Check the results offline

From the repository root, run the following with Python 3.11 or later. It uses the standard library and the included evaluation records.

```sh
python scripts/replay_results.py
```

The output gives Hit@1, Hit@10, Recall@10, nDCG@10 and latency percentiles for Hybrid, Jev PRE, Jev POST and the matched REF-142 timing run. Each record contains the question ID, relevant article IDs, ten ranked IDs and measured times in seconds. The BERT quality sweep used SiliconFlow article vectors. The matched timing run used local vectors. The original TAG, REF and Qwen quality runs are available here at aggregate level only.

## Original experiment data

Extract the companion archive `Group27-experiment-data.zip` into the repository root to inspect the v3 BERT checkpoint and label bundle, matched REF timing records, local corpus vectors, and original Hybrid/PRE/POST rankings and manifests. The archive preserves the paths expected by the experiments. Raw STARD and the base BGE-M3 model have separate download instructions in the data and experiment guides.

## Run the test suite

```sh
python -m pip install -e ".[test]"
python -m pytest
```
