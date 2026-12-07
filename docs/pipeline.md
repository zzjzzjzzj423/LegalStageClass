# Retrieval pipeline

STARD contains 55,348 articles. Grouping article titles by document gives 1,258 documents. Documents can belong to several of the 22 legal domains. Each question can reference several articles.

For each question, BGE-M3 ranks domains and visits the top four in order. Each contributes documents not already selected. When adding a domain would exceed the 255-document budget, the navigator ranks its remaining document titles by similarity to the question, fills the available slots and stops. All six methods start from this directory.

| Configuration | Ranking inside the directory | Implementation |
| --- | --- | --- |
| Hybrid | Rank articles with BM25 and BGE-M3, fuse the complete rankings with reciprocal rank fusion (RRF, constant 60) and take ten. | [Retrieval operators](../src/legal_stage_class/retrieval.py) |
| Jev PRE | Jev ranks document titles. Run Hybrid on articles in the top two documents. | [Experiment runner](../src/legal_stage_class/experiment.py) |
| Jev POST | Jev ranks the Hybrid top 30 using article titles and text. Return ten. | [Experiment runner](../src/legal_stage_class/experiment.py) |
| BERT TAG-004 | Score label overlap, cap the direct score at one and fuse the BM25, dense and label routes with weights 10%, 65% and 25%. | [BERT comparison](../scripts/compare_bert_v3_v8.py) |
| BERT REF-142 | Add reference evidence from up to 216 similar training questions. Cap the direct score at one and reference bonus at four. Fuse with weights 9%, 60% and 31%. | [Reference scoring](../src/legal_stage_class/reference_bonus.py) |
| Qwen | Qwen3-Reranker-8B scores the Hybrid top 30 using question, title and article text. Return ten. | [Provider integration](../src/legal_stage_class/providers.py) |

The label routes keep up to 1,000 articles each. The BERT sweep selected settings on the same 308 questions used to report quality. The comparison therefore describes this benchmark. The [report](report.pdf) discusses candidate loss, ranking quality and the cost of each intervention.
