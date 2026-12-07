# BERT label experiments

The tagger predicts legal concepts from each question. TAG uses overlap between query and article labels. REF also retrieves training questions by label overlap and rewards articles cited by those questions. The final tagger uses a 1,651-label vocabulary and a threshold of 0.75.

## Training and prediction

The [training driver](../scripts/run_query_tagging.py) accepts a processed STARD dataset, a label bundle and a cached Chinese BERT base model. Extract the companion experiment-data archive into the repository root for the original label bundle and checkpoint. The label bundle includes `concept_vocab.json` and weak labels. The [offline annotator](../scripts/label_concepts_v2.py) and [training code](../scripts/train_tagger.py) describe their construction and use. Install the navigation and tag-retrieval extras and prepare the training inputs before running:

```sh
python scripts/run_query_tagging.py --help
python scripts/run_query_tagging.py --train-refined
python scripts/run_query_tagging.py --final-only
```

The training split has 1,112 questions and the validation split has 123. The checkpoint records its label vocabulary and prediction threshold. The paths printed by the driver identify the checkpoint and predictions.

## Final comparison

The [comparison script](../scripts/compare_bert_v3_v8.py) runs 40 TAG and 160 REF settings on the fixed directory for each final question. It reads the original v3 label bundle, trained checkpoint, saved predictions, domain routes and cached BM25 and SiliconFlow BGE-M3 rankings. These large experiment artifacts are external inputs. The checkout alone does not reproduce the original sweep from those caches.

```sh
python scripts/run_query_tagging.py --evaluate-final --label-v8
python scripts/compare_bert_v3_v8.py
```

The first command evaluates the REF default. The second evaluates both families. The paper calls the script's v3-004 and v8-142 configurations TAG-004 and REF-142. See the [full sweep](Group27_results.md) for the weights, hit counts and scores of every setting. The settings were selected by Hit@10 on the final questions. REF-134 tied REF-142 on this metric.

## Timing

[Matched timing](../scripts/time_ref142_matched.py) measures from domain navigation to the top ten on the same workstation as Hybrid and Jev. It uses local corpus vectors, CPU navigation and GPU BERT prediction. Offline [replay](../scripts/replay_results.py) recomputes the timing percentiles and the scores of these rankings. The quality comparison in the paper uses the original SiliconFlow vectors.
