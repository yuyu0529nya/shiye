# Qilin 公开方法与拾页对照

本轮在同一批官方候选上测试了搜索 DCN 和推荐中文 BERT，也回放了拾页的全库推荐召回。三项实验分别回答候选找得够不够全、排序能不能把用户点过的笔记往前提，以及论文分数能接近多少。

## 全库推荐召回

新方法用 LightGBM 判断最近被点击的哪些笔记值得补进前 100。与既有的近期点击召回相比，两个测试范围都找回了更多点击。

| 测试范围 | 请求数 | 原方案 | 学习式准入 | 净增命中 | 95% 配对区间（百分点） |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 官方公开集 · 全库 Recall@100 | 11,115 | 6.0078% | **6.2527%** | +127 | [+0.16578, +0.33181] |
| 较晚集 · 原候选池外 Recall@100 | 12,516 | 1.8923% | **1.9843%** | +51 | [+0.05324, +0.13510] |

公开集新增 164 次命中、损失 37 次，较晚集新增 63 次、损失 12 次。两次回放保留每条请求的原前十顺序，最终结果最多 100 篇。较晚集只从原系统候选池外补结果，分母仍是该请求全部已知点击。两批数据的日期窗口有重叠。[原滚动召回协议](recommendation-rolling-recall.md)

独立复算核对了结果数量、去重、前十位、新增和丢失命中。按半小时分块重采样，公开集区间为 **[+0.15777, +0.40539] 个百分点**，较晚集为 **[+0.06164, +0.11612] 个百分点**。分别去掉任意一个时间段后，两批的差值仍为正。收益来自有阅读历史的请求。

模型读取冻结的语义相似度、近期点击和曝光、原榜名次。用 1,135 次更早请求训练，在随后 1,670 次请求选规则，再用 2,123 次请求确定权重。最终用模型名次和原榜名次做 60/40 融合，每次最多让 20 个新候选竞争第 11 到 100 位。训练数据中候选量为 238,350 条，其中 2,110 条有曝光记录。选择出的设置把未曝光候选当作隐式负样本，另试过降权和只用实际曝光。两项测试均使用冻结权重。

[`rank_rolling_candidates`](../../src/backend/qilin_rolling_admission.py) 提供独立的准入函数。传入原榜、按 ID 升序的候选、各候选的原榜倒数名次和 LightGBM 分数，可复算最终排序。原榜前十保留原顺序，输出总数和原榜相同。同分按候选 ID 排序。公开及较晚两组共 23,631 条请求的完整候选顺序均与冻结方案逐条一致。[回放清单](benchmarks/qilin-next-round.json)

可以从已构建的离线特征重训准入模型。输入是 NPZ，包含候选特征矩阵 `features`、点击标签 `labels`、曝光标记 `observed`、按请求排列的候选数 `groups` 和列名 `feature_names`。列顺序见复跑清单。服务器用 1,135 条冻结拟合请求、238,350 行候选特征重训，模型文件与原模型逐字节一致。[复跑清单](benchmarks/qilin-next-round.json)

```bash
PYTHONPATH=src uv run --with lightgbm==4.6.0 python -m backend.offline.train_qilin_rolling_admission \
  --features outputs/rolling-admission/fit-features.npz \
  --output outputs/rolling-admission/admission.lgb
```

只用真实曝光训练时，有点击和未点击候选的请求只有 410 次，学习式准入在早期验证未超过原规则。把现有热度半衰期从两小时改成半小时，完整公开集的 Recall@100 为 6.0129%，差值区间跨零。

## 官方候选上的排序

MRR@10 衡量首个点击结果在前十出现的位置。拾页的同场实验使用相同候选和点击标注。作者发布的评测配置默认取公开文件的前 1,000 条，拾页单独汇报这一范围，便于与配置及论文分数对照。完整公开集分数另行列出。[Qilin 官方基线](https://github.com/RED-Search/Qilin/tree/299c02667e1dc98dd8e62aa5e13a8e04a9d0363b/baselines) · [推荐 VLM 配置](https://github.com/RED-Search/Qilin/blob/299c02667e1dc98dd8e62aa5e13a8e04a9d0363b/baselines/config/recommendation_vlm7B_config.yaml) · [论文表 10](https://arxiv.org/html/2503.00501v1#S5.T10)

| 方法与范围 | 请求数 | 拾页既有实验 | 本轮 MRR@10 | 论文 MRR@10 |
| :--- | ---: | ---: | ---: | ---: |
| 搜索 DCN · 官方文件前段 | 1,000 | 0.52933 | 0.55020 | 0.5600 |
| 搜索 DCN · 完整公开集 | 6,192 | 0.53656 | 0.54991 | — |
| 搜索 DCN · 完整公开集，移除聚合统计与用户快照 | 6,192 | 0.53656 | 0.50859 | — |
| 搜索 DCN · 完整公开集，改用过去日志重建统计 | 6,192 | 0.53656 | 0.51519 | — |
| 推荐中文 BERT · 官方文件前段 | 1,000 | 0.59720 | 0.62221 | 0.6346 |
| 推荐中文 BERT · 完整公开集 | 11,115 | 0.60388 | 0.60810 | — |
| 推荐中文 BERT · 较晚集 | 12,516 | 0.58967 | **0.61145** | — |
| 推荐 BERT 与拾页融合 · 完整公开集 | 11,115 | 0.60388 | 0.60865 | — |
| 推荐 BERT 与拾页融合 · 较晚集 | 12,516 | 0.58967 | **0.60939** | — |
| 推荐中文 BERT 继续训练 · 完整公开集 | 11,115 | 0.60388 | **0.61451** | — |
| 推荐中文 BERT 继续训练 · 较晚集 | 12,516 | 0.58967 | **0.61488** | — |

**搜索 DCN。** 沿用公开 DCN 架构和抽样设置，使用公开中文 BERT 向量替代配置中指向作者内部路径的已训练 DPR 向量。公开集配对差值 **+0.01336**，95% 区间 [+0.00249, +0.02439]。去掉时点未能确认的笔记统计和稠密用户快照后，差值为 **−0.02797**，区间 [−0.03832, −0.01746]。用此前已结束且经过至少一分钟的训练请求重建点击和曝光统计后，分数从 0.50859 回到 0.51519，仍低于既有方案。拾页继续采用已有搜索重排。

上述三组均用冻结的 DCN 权重和 BERT 向量在 L40S 上重新计算。每组覆盖全部 6,192 次请求和 128,190 个候选，每组的预测分数文件与原实验逐字节一致。[搜索权重、数据与分数摘要](benchmarks/qilin-next-round.json)

### 重训或回放搜索 DCN

下载 `notes`、`user_feat`、`search_train`、`search_test` 和官方搜索点击标注。滚动特征还会读取 `recommendation_train`，按请求时间重建之前的点击和曝光。文本向量使用固定版本的中文 BERT。[Qilin 数据版本](https://huggingface.co/datasets/THUIR/Qilin/tree/2d79000cef450b99f6423357ce86e5c132d32dd5) · [搜索点击标注](https://raw.githubusercontent.com/RED-Search/Qilin/299c02667e1dc98dd8e62aa5e13a8e04a9d0363b/datasets/search.test.qrels.csv)

```bash
PYTHONHASHSEED=0 PYTHONPATH=src uv run --with torch-optimizer==0.3.0 \
  python -m backend.offline.train_qilin_search_dcn \
  --data-dir datasets --qrels-dir qrels --encoder-dir models/bert-base-chinese \
  --metadata snapshot --output outputs/qilin-search-dcn
```

默认训练八轮，在更早的开发集选检查点，再对公开候选打分。`--metadata static` 移除聚合统计和用户快照，`--metadata rolling` 使用过去日志重建特征。回放时可传入同次实验的 `--checkpoint` 和 `--embedding-cache`，复用训练后的权重与文本向量。

新版入口逐条复现了三组冻结分数。`snapshot` 版还做了一次完整重训，从公开 Parquet 重新编码 **37,440 条查询和 657,950 篇笔记**，再用 30,076 条请求训练八轮。文本向量和最终预测文件均与原实验逐字节一致，八轮的训练损失与开发集指标也一致。完整公开集的 MRR@10 为 **0.54991**，前 1,000 条为 **0.55020**。[复跑清单](benchmarks/qilin-next-round.json)

### 中文 BERT 推荐排序

**推荐中文 BERT。** 输入 Qilin 提供的推荐请求文本与候选笔记的标题和正文，用更早的 59,048 次请求重训。另在训练之后的 308 次独立开发请求中选定了 60% BERT、40% 拾页的名次融合。较晚集上纯 BERT 的提升为 **+0.02177**，95% 区间 [+0.01555, +0.02797]。完整公开集上纯 BERT 和融合的区间均跨零。

**继续训练。** 在同一批早期请求上增加一轮训练，重新抽取每条请求的点击和曝光负例，用早于公开测试的开发请求选模型。完整公开集 MRR@10 从 0.60388 升到 **0.61451**，95% 配对区间 [+0.00497, +0.01634]。较晚集从 0.58967 升到 **0.61488**，区间 [+0.01917, +0.03170]。同一模型的官方文件前 1,000 条得到 0.62162，一轮模型在这段的分数为 0.62221。两套完整测试均单独报告。

第三轮从同一份两轮权重出发，两组共用相同的 59,048 对点击和未点击笔记，一组继续做二分类，另一组加入同请求内的排序损失。400 条开发请求的 MRR@10 分别为 **0.61107** 和 **0.60462**，低于原两轮权重的 **0.61843**。本轮保留原两轮权重。

**时序重排对照。** 在原榜前十内重新融合已有模型名次，较晚集得到 0.59511。加入近期活动统计得到 0.59638，额外增加 0.00126。使用逐条核对过历史时间的公开集对照为 0.60388 → 0.60374，95% 区间跨零。

### Qwen2-VL-7B 首轮正式对照

三个 7B 方案使用同一份权重，在官方文件前 1,000 条请求、18,437 个固定候选上打分。首轮训练累计用到 9,600 条更早请求，开发集选出了第 500 步权重。三套分数均通过公开 Parquet 独立复算。[分数与核验清单](benchmarks/qilin-next-round.json)

| 方案 | MRR@10 | MAP@10 |
| :--- | ---: | ---: |
| 拾页既有图文排序 | 0.59720 | 0.45298 |
| 两轮中文 BERT | 0.62162 | 0.46714 |
| 7B · 文字 | 0.58458 | 0.43814 |
| 7B · 文字与候选封面 | 0.58475 | 0.43504 |
| 7B · 文字与候选、历史封面 | 0.59535 | 0.43767 |
| 中文 BERT 与历史封面 7B 等权名次融合 | **0.62416** | 0.46284 |
| Qilin 论文 VLM 参考 | 0.6394 | 0.4890 |

带历史封面的 7B 比论文参考低 **0.04405**，比同候选的 BERT 低 **0.02627**，后者的 95% 用户配对区间为 [−0.05169, −0.00114]。等权融合的 MRR@10 比 BERT 高 **0.00253**，区间为 [−0.01647, +0.02231]，MAP@10 则低 0.00430。续训继续使用同一组 BERT 分数作为对照。[论文表 10](https://arxiv.org/html/2503.00501v1#S5.T10)

单加候选封面的整体 MRR@10 变化为 **+0.00017**，区间跨零。按点击结果是否有封面分组，有封面的 734 条请求提升 **0.02213**，没有封面的 266 条请求下降 **0.06044**。点击标签用于离线诊断。再加历史封面时，整组 MRR@10 增加 **0.01060**，区间为 [−0.00347, +0.02473]。首个点击进入第 1 位的请求有 81 条，离开第 1 位的有 64 条。进入与离开前十的请求各有 11 条。

### 在更早的数据上选择融合规则

用固定的 BERT 和首轮 7B 权重打分。学习式融合从 512 条更早请求中拟合，只读取两路模型名次、候选封面是否可用、封面比例及阅读历史长度。四种规则在随后 256 条请求上选择，全部请求都早于公开测试，选型时避开了两种模型原来用于挑检查点的请求。[选型与公开候选复核](benchmarks/qilin-next-round.json)

| 方案 | 开发集 MRR@10 |
| :--- | ---: |
| 两轮中文 BERT | **0.60051** |
| BERT 75% 与 7B 25% 名次融合 | 0.59864 |
| 等权名次融合 | 0.58321 |
| 按封面与名次学习融合 | 0.59586 |

开发集选中纯 BERT，三种融合相对 BERT 的 95% 配对区间均跨零。冻结该决定后回放前 1,000 条官方请求，MRR@10 仍为 **0.62162**。

### 第 2,000 步续训对照

累计用 16,000 条更早的请求拟合，由 192 条开发请求选出第 2,000 步权重。正式评测沿用前 1,000 条请求和 18,437 个候选，每次请求独立分批。历史封面的 MRR@10 从 0.59535 升至 **0.62677**，95% 用户配对区间为 [+0.00934, +0.05255]，与论文参考 0.6394 相差 0.01263。172 条请求的首位换成点击笔记，130 条请求的首位失去点击笔记。[固定候选与独立复算](benchmarks/qilin-next-round.json)

与两轮中文 BERT 等权融合得到 **0.63044**，相对同场 BERT 的提升为 0.00882，95% 配对区间 [−0.00715, +0.02577]。这组融合作为离线对照保留，BERT 继续作为部署候选。

更换为第 2,000 步权重后，用同一批 512 条早期请求拟合，并用之后的 256 条请求重选融合规则。BERT、四分之一 7B 权重、等权融合和学习式融合的开发集 MRR@10 分别为 0.60051、0.60734、**0.61093** 和 0.60262。开发集选中等权融合，锁定后在 1,000 条官方请求上独立复算得到 **0.63044**。正式集的 Recall@10 从 0.75715 降至 0.75490，MRR@10 的配对区间仍跨零。[校准与独立复核](benchmarks/qilin-next-round.json)

### 另外 2,000 条官方请求

在官方文件的第 1,001 到 3,000 条请求上，沿用已冻结的 BERT、7B 和融合规则。两张卡按请求分批处理 30,973 个候选，合并后通过独立复算。

| 方案 | MRR@10 | 相对 BERT 的 95% 用户配对区间 |
| :--- | ---: | ---: |
| 两轮中文 BERT | **0.61501** | — |
| 7B · 文字与候选、历史封面 | 0.60005 | [−0.02914, −0.00041] |
| BERT 与 7B 等权名次融合 | 0.60474 | [−0.02094, +0.00060] |

这一批等权融合使 159 条请求的点击笔记进入首位，192 条离开首位。相对 BERT 的分差由前 1,000 条的 +0.00882 变为 −0.01027。本轮选用 BERT。[后续 2,000 条的逐请求汇总](benchmarks/qilin-next-round.json)

第 6,000 步的 7B 在同一批额外请求上得到 **0.60989**，等权融合得到 **0.61792**，同场 BERT 为 **0.61501**。融合高 0.00291，95% 用户配对区间为 [−0.00636, +0.01357]。这批结果单独反映第 6,000 步权重的表现。[额外候选与独立评分记录](benchmarks/qilin-next-round.json)

### 全量训练的最终对照

7B 共用 59,048 条早期请求训练 7,381 步。192 条开发请求选出最后一步，开发集 MRR@10 为 **0.62080**。以下正式对照均按官方配置复算前 1,000 条请求、18,437 个候选，每条请求独立分批。

| 方案 | MRR@10 | MAP@10 |
| :--- | ---: | ---: |
| 两轮中文 BERT | 0.62162 | 0.46714 |
| 7B · 文字 | 0.62875 | 0.47358 |
| 7B · 文字与候选封面 | 0.62899 | 0.47317 |
| 7B · 文字与候选、历史封面 | **0.63111** | 0.47202 |
| BERT 与历史封面 7B 等权名次融合 | 0.62646 | 0.47037 |
| Qilin 论文 VLM 参考 | 0.6394 | 0.4890 |

历史封面组比首轮同输入的 0.59535 高 **0.03577**，95% 用户配对区间 [+0.01249, +0.05850]，与论文参考相差 **0.00829**。第 6,000 步在同场为 0.63241，与最终权重只差 0.00130，区间跨零。最终权重比同场 BERT 高 0.00949，区间 [−0.00801, +0.02967]。使用纯文字的 7B 在续训后也提升了 **0.04416**。

最终权重加入候选封面的增益是 **0.00024**，再加历史封面的增益是 **0.00212**，两个区间均跨零。两轮 BERT 在完整公开集和较晚集均有稳定增益，本轮将其保留为部署候选。三种 7B 输入方式的逐候选分数均通过独立评分器复算。[全量评测与权重复核](benchmarks/qilin-next-round.json)

### 少打分一些候选

在同一批 308 次开发请求选评分预算。两版 BERT 都选出了同一个规则。先用已有 BGE 排序，再给前十内的候选做 BERT 打分，最后以 BERT 60%、BGE 40% 融合这部分的名次。只计算 BGE 和 BERT 两路分数。

| 完整测试请求 | 拾页既有 MRR@10 | BGE 前十加 BERT | 对全部候选跑 BERT | 每次 BERT 平均打分量 |
| :--- | ---: | ---: | ---: | ---: |
| 公开 11,115 次 · 训练一轮 | 0.60388 | 0.60889 | 0.60810 | 16.14 → 7.61 |
| 较晚 12,516 次 · 训练一轮 | 0.58967 | 0.60471 | 0.61145 | 14.63 → 7.32 |
| 公开 11,115 次 · 训练两轮 | 0.60388 | **0.61263** | 0.61451 | 16.14 → 7.61 |
| 较晚 12,516 次 · 训练两轮 | 0.58967 | **0.61032** | 0.61488 | 14.63 → 7.32 |

两轮模型的前十方案带来的配对变化，在公开集为 **+0.00874**，95% 区间 [+0.00335, +0.01392]，在较晚集为 **+0.02065**，区间 [+0.01562, +0.02541]。在 L40S 上串行测试 160 个请求，BERT 打分阶段的 P95 由 **101.39 ms 降到 17.16 ms**，计入读取笔记文本、分词和推理。把单请求打分和离线批量打分逐条对照，两种预算各出现 1 次 BERT 第一名变化。上线前还需回放实际服务的批处理方式并测全链路延迟。

随后用每次只打分一个请求的方式回放两套完整数据。前十方案在公开集得到 **0.61253**，配对区间为 [+0.00338, +0.01382]，较晚集得到 **0.61038**，区间为 [+0.01563, +0.02547]。两项与跨请求批量打分的结果相差均小于 0.00010。

### 复跑两轮中文 BERT

准备支持 bfloat16 的 CUDA GPU。将 Qilin 的 `notes`、`recommendation_train` 和 `recommendation_test` 下载到 `datasets`，保留数据集的子目录。将官方推荐标注保存为 `qrels/recommendation.test.qrels.csv`。模型使用下面固定版本的中文 BERT。[Qilin 数据](https://huggingface.co/datasets/THUIR/Qilin/tree/2d79000cef450b99f6423357ce86e5c132d32dd5) · [推荐点击标注](https://raw.githubusercontent.com/RED-Search/Qilin/299c02667e1dc98dd8e62aa5e13a8e04a9d0363b/datasets/recommendation.test.qrels.csv)

```bash
hf download google-bert/bert-base-chinese \
  --revision 8f23c25b06e129b6c986331a13d8d025a92cf0ea \
  --include config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt \
  --local-dir models/bert-base-chinese

PYTHONPATH=src uv run --with torch-optimizer==0.3.0 \
  python -m backend.offline.train_qilin_rec_bert \
  --data-dir datasets --qrels-dir qrels --encoder-dir models/bert-base-chinese \
  --output outputs/qilin-rec-bert
```

程序按请求时间拆分拟合、开发和公开测试，开发集用于选检查点。两轮的训练结果分别写到 `one-round` 和 `continued`，包含权重、逐候选分数和汇总。给出 `--checkpoint outputs/qilin-rec-bert/continued/bert-cross.pt` 可以直接回放已训练的第二轮，以官方候选原顺序处理同分笔记。服务器实测使用 NVIDIA L40S、PyTorch 2.7.1+cu126、Transformers 4.57.6 和 DuckDB 1.4.4。

用已冻结的第二轮权重复跑时，完整公开集的候选分数文件逐字节一致，MRR@10 为 **0.61451**。从公开数据重新训练时，一轮和两轮的完整公开集 MRR@10 分别为 **0.60738** 和 **0.61283**。下面分别列出两个评估范围的复跑分数和原实验分数。

| 公开数据重训 | 前 1,000 条 MRR@10 | 完整公开集 MRR@10 |
| :--- | ---: | ---: |
| 一轮 · 复跑 / 原实验 | 0.62517 / 0.62221 | 0.60738 / 0.60810 |
| 两轮 · 复跑 / 原实验 | 0.61852 / 0.62162 | 0.61283 / 0.61451 |

[机器可读的回放与复核汇总](benchmarks/qilin-next-round.json)

### 从逐候选分数复算指标

用公开测试文件和官方点击标注，可以从 `qid,pid,score` 格式的分数表复算全部 8 项指标。程序检查每条请求的候选是否齐全，并拒绝重复、错位或非有限的分数。同分沿用候选原顺序。三组搜索 DCN 和两轮推荐 BERT 的完整公开集已经用这条入口复核。[复核清单](benchmarks/qilin-next-round.json)

```bash
PYTHONPATH=src uv run python -m backend.offline.evaluate_qilin_candidate_scores \
  --scene search --data-dir datasets --qrels-dir qrels \
  --scores outputs/qilin-search-dcn/official-scores.csv
```

复核只包含前 1,000 条请求的分数表时加 `--stop 1000`，推荐实验改用 `--scene recommendation`。

### 回放 Qwen2-VL-7B 推荐排序

准备 Qilin 的 `notes`、`recommendation_test`、点击标注和解压后的 `image/` 目录。模型采用固定版本的 Qwen2-VL-7B-Instruct。`--checkpoint` 指向训练输出的目录，其中包含 `adapter_config.json`、`adapter_model.safetensors` 和 `classifier.pt`。[基础模型版本](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/tree/eed13092ef92e448dd6875b2a00151bd3f7db0ac) · [数据与图片下载](../../README.md#数据集与下载)

```bash
hf download Qwen/Qwen2-VL-7B-Instruct \
  --revision eed13092ef92e448dd6875b2a00151bd3f7db0ac \
  --local-dir models/Qwen2-VL-7B-Instruct

PYTHONPATH=src uv run --with peft==0.18.0 --with bitsandbytes==0.47.0 \
  --with transformers==4.57.6 python -m backend.offline.evaluate_qilin_rec_vlm \
  --data-dir datasets --qrels-dir qrels --image-dir image \
  --base-dir models/Qwen2-VL-7B-Instruct --checkpoint outputs/qilin-rec-vlm/checkpoint \
  --output outputs/qilin-rec-vlm/history --mode history
```

默认回放公开集的前 1,000 次请求。每次请求的候选一起补齐，再按每批最多 20 篇前向计算。分数相同时保留候选原顺序。`--mode candidate` 只看候选封面，`--mode text` 只看文字。标题、正文、图片路径来自公开笔记表，单独存放图片路径时可用 `--cover-paths` 提供带 `note_idx` 和 `image_path` 的 Parquet。评测输出记录逐候选分数、评分口径和输入摘要。[Qilin 官方评测器](https://github.com/RED-Search/Qilin/blob/299c02667e1dc98dd8e62aa5e13a8e04a9d0363b/baselines/src/evaluator.py)

在 NVIDIA L40S 上用第 500 步适配器回放了 64 条较早开发请求。1,036 个候选的分数文件与服务器实验逐字节一致。公开测试的模型由开发集选定，论文差距以正式测试结果计算。[回放环境及文件摘要](benchmarks/qilin-next-round.json)

### 训练推荐 VLM 适配器

在回放所需文件的基础上准备 `recommendation_train`。训练按时间划分拟合集和开发集，每步取 8 条请求，每条抽取一篇点击笔记和一篇曝光未点笔记。4 位量化的 Qwen2-VL 主模型配合秩为 16 的 LoRA 和一个分类头。后续回放用开发集选出的 `step-*` 目录。[Qilin 发布的训练配置](https://github.com/RED-Search/Qilin/blob/299c02667e1dc98dd8e62aa5e13a8e04a9d0363b/baselines/config/recommendation_vlm7B_config.yaml)

```bash
PYTHONPATH=src uv run --with peft==0.18.0 --with bitsandbytes==0.47.0 \
  --with transformers==4.57.6 --with torch-optimizer==0.3.0 \
  python -m backend.offline.train_qilin_rec_vlm \
  --data-dir datasets --qrels-dir qrels --image-dir image \
  --base-dir models/Qwen2-VL-7B-Instruct --revision eed13092ef92e448dd6875b2a00151bd3f7db0ac \
  --steps 1200 --output outputs/qilin-rec-vlm
```

加 `--prepare` 可先核对输入和时间切分。已有检查点时，在原输出目录运行同一命令可从最近检查点续训。输入清单会记录 Parquet、模型配置和验证分批方式。要继续到完整拟合预算，使用 `--steps 7381 --extend-budget`。在同一依赖环境下可用 `torchrun --standalone --nproc-per-node=2 -m backend.offline.train_qilin_rec_vlm` 双卡训练，并传入相同训练参数。

在单张 L40S 上用 16 条拟合请求跑了两步，模型权重张量与服务器原训练入口逐项一致，16 条开发请求的 8 项指标也一致。另用 24 条拟合请求对比连续训练三步和从第 2 步接续，两次运行的权重、优化器状态、随机数状态和开发集指标一致。双卡另跑相同的两步，原训练入口和公开入口的权重、优化器状态、每张卡的随机数状态和开发集指标逐项一致。[核验记录和程序摘要](benchmarks/qilin-next-round.json)
