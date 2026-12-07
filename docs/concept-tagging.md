# 用现有标注训练 BERT 并给测试 query 打标签

在项目根目录打开 PowerShell。训练和标签预测使用本地模型和项目里的标注。

## 训练两阶段 BERT

```powershell
python .\scripts\run_query_tagging.py --train-refined
```

第一阶段默认训练一轮，使用全部 55,348 条法条和 1,112 条 `tune_train` query 的现有标注。第二阶段加载第一阶段权重，在同一批训练 query 和固定抽样的 1,024 条法条上继续训练三轮。两个阶段使用同一批 123 条留出 query 验证。

已有第一阶段模型时，可以直接继续微调。以下命令使用项目里已有的第一阶段权重。

```powershell
python .\scripts\run_query_tagging.py --train-refined --model-dir ".\artifacts\query-tagging\bert-20261108-212404-951795\tagger"
```

微调完成的模型保存在 `artifacts/query-tagging/bert-…/tagger`，完整路径会打印在终端。该目录中的 `concept_labels.json` 记录训练 query ID、验证指标和预测阈值。单独运行 `--train-only` 可以只跑第一阶段。训练时的 `--epochs` 调整第一阶段轮次，第二阶段固定三轮。

## 给 final 打标签

看到训练输出 `Saved BERT to` 后运行。

```powershell
python .\scripts\run_query_tagging.py --final-only
```

命令会选择最近保存完成且匹配当前数据集和词表的模型，给 `final` 中的 308 条测试 query 打标签。结果在 `artifacts/query-tagging/final-…/final_query_tags.json`，完整路径也会打印在终端。

打开结果文件的 `predictions` 可以查看问题原文、预测标签名称和分数。预测默认使用在留出 query 上选出的阈值。所有标签分数都低于阈值时，保留分数最高的一项，并把 `used_top1_fallback` 标记为 `true`。如果一批不同的问题都得到几乎相同的标签和分数，脚本会报错并要求重新训练。

预测时可以加 `--model-dir "模型目录"` 指定模型。

## 第八版：先用公共领域目录缩小候选

```powershell
python .\scripts\run_query_tagging.py --evaluate-final --label-v8
```

第八版复用 GitHub 的 [308 题正式实验实现](https://github.com/zzjzzjzzj423/LegalStageClass/blob/553e2e9ea49f0433e950c519279ada8bc066220e/docs/experiment-results.md)。本地 BGE-M3 在 22 个可重叠领域中选前 4 个，按顺序合并、去重法规文件。如果下一个领域会超出 255 份文件，只对该领域新增的文件按标题相似度补满剩余名额，然后停止。目录中的全部条文进入检索。

BM25、Dense、标签路都先限制在该目录，再分别取最多 1,000 条。仍使用第七版的 BERT 预测和全训练集相似题匹配。第八版默认取最多 216 道相似训练题，直接标签分封顶 1，参考法条加分封顶 4；BM25、Dense、标签路以 9% / 60% / 31% 做加权 RRF（常数 60）。参考法条加分按相似题中的引用次数归一化，目录外法条不会进排名。Dense 继续用第七版已有的 SiliconFlow BGE-M3 向量缓存，运行不调用 API、不重新训练，也不额外做 PRE 的两文件筛选或 POST 的重排。

粗分类权重放在 `models/bge-m3`。新环境没有这份权重时，安装支持加载该权重的 PyTorch（2.6 或更高）、Transformers 和 huggingface_hub，再从项目根目录下载固定版本：

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', revision='5617a9f61b028005a4858fdac845db406aefb181', local_dir='models/bge-m3', allow_patterns=['config.json','pytorch_model.bin','tokenizer.json','tokenizer_config.json','sentencepiece.bpe.model','special_tokens_map.json'])"
```

终端给出的运行目录中，`domain_routes.jsonl` 记录每题的领域、文件和候选条文数量；`final_metrics.json` 同时报告目录覆盖和最终检索指标。

在同一批 308 题上，目录平均保留 237.05 份文件、10,476.98 条法条。参考条文保留率为 88.26%（逐题平均），32 道题的参考法条全部被过滤，与原公共目录实验的覆盖统计一致。当前默认参数下，第八版的 Hit@1 为 28.57%（88 题），Hit@10 为 71.10%（219 题），Recall@10 为 59.12%，nDCG@10 为 40.78%。

### 第八版调参复跑

早期第八版沿用 75 / 1 / 2 和 16% / 52% / 32%，首条命中 82 道，前十命中 215 道。后续固定目录和 RRF 常数 60，在同一批题上调参。以下是允许较大参考加分时的探索配置：相似题上限 208、直接标签分上限 1、参考条文加分上限 16，融合权重 12% / 56% / 32%。

```powershell
python .\scripts\run_query_tagging.py --evaluate-final --label-v8 --v8-params "208,1,16" --tag-weights "0.12,0.56,0.32"
```

这组在 308 题上首条命中 86 道（27.92%），前十命中 220 道（71.43%）。当前默认配置限制参考加分为 4，在该批题上首条命中 88 道、前十命中 219 道。这些比较和默认配置的选择均使用同一批 `final` 题。

## 第七版：全库检索

在项目根目录运行以下命令，复用已有的第三版 BERT 标签、BM25 排名和 BGE-M3 向量缓存来评测 308 道 `final` 题。

```powershell
python .\scripts\run_query_tagging.py --evaluate-final --label-v7
```

标签路按重合标签数选最多 75 道相似训练题。法条直接标签分上限为 1，条文加分上限为 2，按这些训练题中的引用次数归一化。加权 RRF 的常数为 60，BM25、Dense、标签路默认权重分别为 16%、52%、32%。在用于选参的这批 `final` 题上，首条命中 93 道（30.19%），前十命中 236 道（76.62%）。本次评测的结果写入终端提示目录中的 `final_metrics.json`。

## 评测 final 的法条检索

训练后用下面的命令跑 308 条 `final` query 的法条检索。脚本先用最近训练完成的匹配模型给 query 打标签，再把 BM25、Dense 和标签重合的结果融合排序。标签重合使用已有的法条弱标注。Dense 从项目根目录的 `.env` 读取 `SILICONFLOW_API_KEY`。首次检索会建立并缓存全量法条的向量。

```powershell
python .\scripts\run_query_tagging.py --evaluate-final
```

可以加 `--query-tags "已有的 final_query_tags.json"` 直接评测已保存的标签。脚本会把检索结果与 STARD 的参考法条比对，并打印 `retrieval/metrics.json` 的完整路径。其中 `hit_at_1` 是第一条返回法条命中的比例，`recall_at_10` 和 `ndcg_at_10` 衡量前十条的召回和排序表现。

使用第四版标签检索时运行：

```powershell
python .\scripts\run_query_tagging.py --evaluate-final --improved-labels
```

默认融合权重按 BM25、Dense、标签顺序为 `0.22,0.44,0.34`。可加 `--tag-weights "0.21,0.35,0.44"` 试用更偏向前十命中的配比。输出包含融合排名、评测结果和每道题的标签证据。这个入口复用项目已有的第三版 BERT、标签和 SiliconFlow 向量缓存，不需要重新训练 BERT 或发 API 请求。

第四版把有条文正文支持的细标签和只从法规标题继承的标签分开，按标签区分度计分，并从 1,112 道训练题的参考法条学习细概念、法规和具体条文标签。123 道留出题用来选标签检索方案，`final` 只用于评测和比较融合权重。要重新跑标签方案选择，可使用 `scripts/run_tag_retrieval_v4.py`；本地需要 NumPy、SciPy 和 scikit-learn。

## 第五版：重做标注，沿用第三版打分

第五版独立保存标注和 BERT。它复核法条正文，收紧容易误匹配的别名，增加细概念和有训练题对应关系支持的复合标签，并保留原有主题和条文功能标签作为覆盖。训练命令从第三版 BERT 初始化同名标签，并在第五版标注上继续微调三轮。法条与训练题生成标注时不使用 `final`。检索时仍由 BERT 给测试题输出一组标签，标签路按共同标签个数排名，三路各取最多 1,000 条，用常数 60 的加权 RRF 取前 10 条。第四版仍用 `--improved-labels`。

训练和测试第五版：

```powershell
python .\scripts\run_query_tagging.py --train-refined --label-v5
python .\scripts\run_query_tagging.py --evaluate-final --label-v5
```

评测复用已有 BM25 排名和 SiliconFlow 的 BGE-M3 向量缓存。默认权重保持 `0.4,0.4,0.2`；可以显式指定 `--tag-weights` 来复核其他固定配比。每次会用相同权重对比第三、第五版，结果写到 `retrieval/metrics.json`。

重建第五版标注可以运行 `python .\scripts\build_labels_v5.py --output "新目录"`。已有输出不会被覆盖。

### v8 REF-142 优化实现单独计时（不用于论文延迟表）

2026-12-01 在 AMD Ryzen 7 5800H / NVIDIA GeForce RTX 3060 Laptop GPU 上使用 PyTorch 2.0.0、CUDA 11.8、4 个 CPU 计算线程，逐题运行 REF-142。BERT 和 BGE-M3 查询编码在 GPU 上执行，BM25、标签匹配、向量打分及融合在 CPU 上执行。计时从查询进入领域导航到返回前十条法条并同步 GPU，排除模型加载、索引构建与离线法条向量生成。全部方法使用同一客户端电脑（项目组确认），不同方法的计算设备和远程服务开销有所不同。

308 个逐题耗时的 P50 为 0.191861 秒，P95 为 0.319030 秒。此次 Dense 使用本机 BGE-M3 编码的法条向量，原质量评测使用 SiliconFlow BGE-M3 缓存。本次 Hit@1 为 28.57%，Hit@10 为 71.10%，Recall@10 为 59.06%，nDCG@10 为 40.74%。延迟属于该本地 GPU 配置。本地归档位于 `artifacts/ref142-gpu-timing/`。

### v8 REF-142 与 Hybrid/Jev 一致的端到端计时

在同一工作站按原表顺序运行全部 308 题，从领域导航到 Top-10 结果构造。共享 BGE-M3 导航与查询编码使用 CPU；采用原 BM25、逐候选 cosine_topk 和同一离线法条向量缓存。BERT 在线标签预测使用 RTX 3060 Laptop GPU，保留 REF-142 的每路 Top-1000 和三路加权融合。模型加载和共享索引构建在逐题计时之前。P50 为 1.782058 秒，P95 为 5.881372 秒。原 0.19/0.32 秒来自矩阵化打分及 GPU 查询编码的优化实现，不能填入原表。逐题数据见 artifacts/ref142-matched-timing/queries.jsonl，复跑前准备第八版的 308 题数据、标签和 BERT 检查点，以及正式 BGE-M3 实验的本地模型和语料向量缓存。在仓库根目录运行 `python scripts/time_ref142_matched.py`。
