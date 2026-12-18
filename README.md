<h1 align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/images/showcase-mobile.webp">
    <img src="docs/images/showcase-desktop.webp" width="1100" alt="拾页 Shiye · 中文笔记搜索与个性化推荐">
  </picture>
</h1>

<p align="center">
  <a href="#从全库到前十">端到端推荐</a> · <a href="#推荐召回">召回</a> · <a href="#排序效果">排序</a> · <a href="#网页演示">演示</a> · <a href="#大模型何时值得调用">推理</a> · <a href="#复核实验">复核</a> · <a href="#本地运行">运行</a>
</p>

**拾页**是一个中文笔记搜索与个性化推荐系统，收录了小红书 Qilin 数据集中的近 **198 万篇笔记**。输入关键词查找笔记，或在发现页根据最近读过的内容探索新主题。

<details>
<summary>封面上的三个数字怎么算？</summary>

封面保留早期版本的对照。搜索和推荐分别比较 BGE 与同批字符 BM25 的 MRR@10，相对提升 3.29% 和 8.21%。推荐翻页复用候选后，64 位用户的 256 对页面内容与顺序一致，第二页服务端 P95 从 14.47 ms 降到 10.95 ms，降幅 24.3%。

[BM25](docs/experiments/bm25.json) · [搜索打分](docs/experiments/benchmarks/search-reranking.json) · [推荐打分](docs/experiments/benchmarks/recommendation-reranking.json) · [翻页耗时](docs/experiments/feed-pages.json)

</details>

## 项目成绩

| 评测问题 | 同批基线 | 拾页 | 范围 |
| :--- | ---: | ---: | :--- |
| 搜索能找回多少点击 · Recall@100 | 23.34% | **65.44%** | 6,192 次搜索，全库检索 |
| 推荐首篇点击排多高 · MRR@10 | DCNMix 0.63814 | **0.64606** | 11,115 次请求，全曝光候选 |
| 多篇点击的排序质量 · MAP@10 | DIEN 0.51338 | **0.52219** | 同一批候选、同一组合模型 |
| 用户在前十能否看到点过的内容 · Hit@10 | 4.135% | **6.940%** | 6,167 次回放，固定前百名单 |

推荐组合版比复测的 DCNMix、DIEN 在各自更强的一项上分别提高 **1.24%** 和 **1.72%**。表内均为离线结果。线上 A/B 采用下方的联合排序与轻度去重方案，真实点击率仍待流量验证。

**[技术报告](docs/experiments/acceptance)**　·　[345 行指标表](docs/experiments/acceptance/scorecard.csv)　·　[模块消融与 CPU 成本](docs/experiments/acceptance/README.md#03-十组消融)　·　[面试提纲](docs/interview.md)

## 从全库到前十

**同样的 100 篇笔记，换一种排法，6,167 次请求中多了 173 次能在前十找到用户点过的笔记。** 我们保留原序列召回，将用户近期兴趣、笔记图文相似度和历史反馈一起用于排序。前两名保持不动，从第三名起适当降低重复内容的优先级。

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/sequence-ab-mobile.svg">
  <img src="docs/images/sequence-ab.svg" width="1000" alt="离线回放中，B 相对 A 的前十命中率从 4.135% 升至 6.940%。相比只用新版排序，轻度去重使前十覆盖的笔记从 29,261 篇增至 33,942 篇。">
</picture>

| Qilin 离线回放 | 前十命中请求 | Hit@10 | NDCG@10 | 覆盖笔记 | 同用户重复率 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A · 原 LambdaRank | 255 | 4.135% | 0.008947 | 32,899 | 23.05% |
| 仅新版排序 | 421 | 6.827% | 0.016975 | 29,261 | 32.99% |
| **B · 新版排序 + 轻度去重** | **428** | **6.940%** | **0.017132** | **33,942** | 23.17% |

**排序贡献了大部分命中提升。** B 相比 A 的 Hit@10 提高 **2.805 个百分点**，按用户配对抽样的 95% 区间为 +2.123 至 +3.523 个百分点。NDCG@10 相对提升 **91.5%**，说明命中的笔记也排得更靠前。

**去重改善了覆盖。** 相比只用新版排序，轻度去重多展示了 **4,681 篇**不同笔记，重复率降低 **9.82 个百分点**，接近 A 组。多命中的 7 次请求仍在统计波动范围内。加大去重力度能覆盖更多笔记，但命中请求降到了 407 次。

这批请求来自 11 月 27 日 22:00 起的后续时段，共 2,940 位用户、24,278 次点击。每次保留 3,000 个召回位置，筛到 210 篇，再选 100 篇排出前十。三组 Recall@100 均为 8.9222%。未召回的点击也参与计分。下节 11.16% 来自当天更早的三个小时。

[完整结果与置信区间](docs/experiments/sequence-ab) · [下载指标表](docs/experiments/sequence-ab/summary.csv) · [训练与部署](tools/sequence_ab) · [线上分流](#线上推荐-ab)

## 推荐召回

**晚间整体 Recall@100 为 11.16%，同一版本的最佳时段为 12.41%（21–22 点）。** 在 12,313 次离线请求中，候选预算保持不变，前百比项目基线净多命中 **143 次**，召回率相对提升 **5.63%**。

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/recall-window-mobile.svg">
  <img src="docs/images/recall-window.svg" width="1000" alt="晚间整体 Recall@100 从 10.57% 提升到 11.16%。19、20、21 点开始的三个小时分别为 10.17%、11.90%、12.41%。">
</picture>

**从近 198 万篇笔记中选出 100 篇，能找回多少用户实际点过的笔记？** 我们先计算每次请求中找回的点击占比，再对所有请求取平均。

三路检索各取 1,000 个位置。第一路融合封面相似度、近期协同过滤和下一次点击预测，另两路分别按文本语义、近期热度找笔记。合并后保留 105 篇核心候选，其他笔记竞争 105 个补充名额。从这 210 篇中选出 100 篇，保留原榜前十，最多替换 20 篇。

| 同批请求上的算法改动 | Recall@100 | 前百命中 | 较上一步 |
| :--- | ---: | ---: | ---: |
| 项目基线 · 三路检索与原筛选规则 | 10.5692% | 3,578 | — |
| 按用户活跃度校正兴趣分数 | 10.8930% | 3,661 | +83 |
| 按相似读者行为选候选，校准前百排序 | 11.0080% | 3,694 | +33 |
| 结合历史反馈、LambdaRank 和神经网络修正换入顺序 | **11.1639%** | **3,721** | **+27** |

**候选池覆盖率提高后，瓶颈转移到了前百筛选。** 在有阅读历史的 12,268 次请求中，210 篇候选的点击覆盖率从 **15.76%** 升到 **17.45%**。单看中活跃用户，新规则新增覆盖的 206 次点击里，只有 28 次进入前百。给新候选统一加分能救回其中 29 次，却也挤掉了 29 次原有命中。最终方案重新学习哪些笔记值得换入，在全部用户中新增 134 次命中、丢失 107 次。

<details>
<summary><b>查看分时段成绩、用户分组和算法取舍</b></summary>

| 北京时间 | 请求数 | 冻结基线 | 最终方案 | 净增命中 |
| :--- | ---: | ---: | ---: | ---: |
| 19–20 点 | 5,594 | 9.7303% | 10.1717% | +38 |
| 20–21 点 | 5,538 | 11.2731% | 11.9012% | +74 |
| 21–22 点 | 1,181 | 11.2413% | **12.4056%** | +31 |

用户活跃度取决于当时已结束超过 60 秒的推荐请求数。同一位用户可以随时间进入不同组。低活跃组（0–3 次）、中活跃组（4–15 次）、高活跃组（至少 16 次）的 Recall@100 分别为 **12.05%、10.57%、11.17%**。

- **为什么做分组？** 直接用个人偏好筛选，整体达到 10.9121%，但 19 点只有 9.9562%。分组修正后，19 点达到 10.0314%，整体为 10.8930%。我们选择后者作为下一轮起点。
- **为什么记录换出代价？** 单独用逐对模型救回 21 次中活跃用户的漏召，也挤掉 18 次其他命中。这个对照组净增 3 次，不能叠加到最终方案上。
- **如何理解增量？** 最后一步相对上一版提升 0.1558 个百分点，按用户配对重采样的 95% 区间为 [+0.0454, +0.2690] 个百分点。19 点这一轮略有回落，仍高于冻结基线。

</details>

本组使用 Qilin **2024 年 11 月 27 日 19–22 点**的日志，覆盖 4,672 位用户、43,370 次请求内去重点击。该窗口经过多轮离线选型，尚未跨日验证。下方公开测试集的 6.2527% 使用不同的请求和历史数据，两个分数不能直接比较。

[算法与评测设计](docs/experiments/adaptive-ranking/README.md#固定预算召回) · [各阶段与用户分组数据](docs/experiments/adaptive-ranking/recall-stages.json) · [指标核验代码](tools/qilin_routing/verify.py)

### 实时兴趣该占几个名额？

最近点过一篇滑雪笔记，就值得给滑雪相关内容固定留 24 个位置吗？在 10,942 次请求的回放中，固定留位让候选少命中 165 次。改成每次分配 0 到 24 个位置，平均使用 13.78 个，同样的 210 篇候选比原版多命中 201 次。

| 同一批公开回放 | 候选命中点击 | 前十命中请求 | Hit@10 | Recall@100 |
| :--- | ---: | ---: | ---: | ---: |
| 原序列方案 | 5,171 | 823 | 7.5215% | 9.4139% |
| 实时通道固定 24 席与联合排序 | 5,006 | 830 | 7.5855% | 11.5091% |
| 自适应分配与分组排序 | 5,372 | 836 | 7.6403% | 11.4586% |
| 再加曝光预测和点击偏好 | 5,372 | **857** | **7.8322%** | **11.6574%** |

**进了候选池，离被用户看到还有多远？** 从固定分配切到自适应分配，找回 449 次点击，丢失 83 次。找回的 449 次中，最后一行有 249 次进入前百，只有 5 次进入前十。候选列只统计有历史的请求，前十与前百包含 63 次冷启动。

最后两行属于探索实验。完整方案比原序列多命中 34 次请求，Hit@10 差值的 95% 区间下界触及零。关闭去重和第十位试放还能多命中 4 次，但前十覆盖少了 7,829 篇笔记。正式 A/B 保持原策略。

[实时推荐体验版](docs/experiments/realtime) · [联合训练](docs/experiments/joint-interest) · [自适应分配](docs/experiments/adaptive-pool) · [负样本对照](docs/experiments/hard-rank) · [历史顺序消融](docs/experiments/interest-sequence)

## 网页演示

搜索「咖啡」时，《你喝的是几档咖啡》在召回阶段排在 **第 85 位**。模型进一步比较搜索词与笔记内容后，它升到 **第 3 位**。详情面板把这条路径直接展示给用户。

<p align="center">
  <a href="docs/images/ranking-detail.jpg"><img src="docs/images/ranking-detail.jpg" width="820" alt="咖啡搜索详情页，召回第 85 位，精排和最终展示均为第 3 位"></a>
</p>

<p align="center">
  <a href="docs/images/home.webp">发现页</a>　·　<a href="docs/images/search.webp">成都旅行攻略</a>　·　<a href="docs/engineering.md">服务架构与部署</a>
</p>

| 环节 | 搜索 | 发现页推荐 |
| :--- | :--- | :--- |
| 理解意图 | 从查询词提取关键词与向量 | 从最近读过的笔记估计当前兴趣 |
| 获取候选 | 合并关键词、语义检索，用命中标题补搜 | 合并阅读转移、内容相似度和近期点击 |
| 排序与反馈 | 比较查询与笔记的匹配程度，记录阶段排名 | 结合历史重排，复用翻页候选，记录曝光与点击 |

本地文本版使用 SQLite 索引，支持 BM25 搜索和阅读转移推荐。下文的图文模型、蒸馏和大模型实验依赖额外权重与特征，分别列出评测范围。

## 排序效果

### 先找得全，再排得准

全库召回从近 198 万篇笔记里选出 100 篇。候选排序只在同一请求已经给出的笔记里决定先后。两者分别衡量“找没找到”和“排得多靠前”。

| Qilin 公开测试 | 同批对照 | 拾页 | 方法 |
| :--- | ---: | ---: | :--- |
| 搜索 Recall@100 | 23.34% | **65.44%** | [关键词 → 语义融合与标题补搜](docs/experiments/benchmarks/search-title-public.json) |
| 推荐 Recall@100 | 6.0078% | **6.2527%** | [近期点击 → 学习式候选筛选](docs/experiments/qilin-baseline-comparison.md#全库推荐召回) |
| 搜索 MRR@10 | 0.51094 | **0.53656** | [字符 BM25 → BGE 与 Qwen3-VL 图文融合](docs/experiments/multimodal-evaluation.md) |

搜索共 **6,192** 次请求，推荐共 **11,115** 次。推荐保留原榜前十名，让新候选竞争第 11 到 100 位，新增 164 次命中、损失 37 次，净增 **127** 次。

<details>
<summary><b>封面带来的独立增益</b>　加入封面后，搜索排得更准吗？</summary>

保持 BGE 的权重为 50%，将另一半从 Qwen3-VL 纯文本打分改成文本与封面各 25%。搜索 MRR@10 从 **0.53350** 提至 **0.53656**，未取整的差值为 **+0.00305**，95% 配对区间为 [+0.00059, +0.00566]。

<img src="docs/images/cover-reranking-results.png" width="900" alt="搜索和推荐的候选封面均有正向贡献。推荐额外使用历史封面时，差值区间跨过零。">

[多模态消融与评测条件](docs/experiments/multimodal-evaluation.md) · [全库召回记录](docs/experiments/benchmarks/catalog-retrieval.json)

</details>

### 同一批曝光候选，谁排得更好？

对 **4,576 位用户、11,115 次请求、179,401 条曝光候选**统一打分。所有方案都能把原先十名以外的候选排进前十。外部基线由本项目适配后复测。

| 推荐排序方案 | MRR@10 | MAP@10 |
| :--- | ---: | ---: |
| [DIEN](https://github.com/WBoxian/Rednote-Qilin-Search-Rec-System) 适配版 | 0.63662 | 0.51338 |
| [DCNMix](https://github.com/shenweichen/DeepCTR-Torch) + 兴趣匹配特征 | 0.63814 | 0.51276 |
| 拾页 · 图文序列联合排序 | 0.64420 | 0.52036 |
| 拾页 · 按时间分段蒸馏 | **0.64621** | 0.52123 |
| 拾页 · 多模型组合 | 0.64606 | **0.52219** |

**相对 DCNMix，多模型组合的 MRR 提升 1.24%，MAP 提升 1.84%。** 蒸馏模型更擅长把第一篇会点开的笔记往前排，多模型组合在多篇点击的综合排序上得分更高。相对拾页原版，两项增益的置信区间均跨过零。

[完整排名与配对区间](docs/experiments/ranking-20261217) · [143 组成绩](docs/experiments/ranking-20261217/scores.csv) · [训练和困难负样本挖掘](tools/qilin_ranking)

<details>
<summary>指标怎么读？和 Qilin 论文能直接比较吗？</summary>

- **MRR@10** 看首篇被点击的笔记。排第 1 得 1 分，排第 3 得 1/3 分，前十没命中得 0 分。
- **MAP@10** 也看后续点击。在前十每个命中位置计算截至该位的准确率，累加后除以去重点击数与 10 的较小值，再对请求取平均。
- **Recall@100** 先算每次请求有多少比例的点击进入前百，再对请求取平均。

按官方代码默认读取的前 1,000 条请求，搜索 DCN-V2 复跑 0.55020，论文报告 0.5600。推荐 Qwen2-VL-7B 图文版复跑 0.63111，论文报告 0.6394。切片和输入条件尚未完全对齐，因此上表使用同候选实测对照。[论文方法复跑记录](docs/experiments/qilin-baseline-comparison.md)

</details>

## 大模型何时值得调用

轻量模型把 A 排第一，新兴趣模型却更喜欢 B。只有两边的前两名刚好互换、分数也足够接近，才考虑让 Qwen4 复核。复核时把两篇笔记交换顺序一起送入模型，再由共享表示的 32 个读出头投票。至少 17 票同意才换位。

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/review-flow-mobile.svg">
  <img src="docs/images/review-flow.svg" width="960" alt="18,820 次请求中调用 Qwen4 共 498 次，改对 62 次，改错 57 次，其余 379 次的首位命中状态不变。">
</picture>

**相对直接接受新提议，复核让 MRR@10 提高了 0.000877。相对保留原轻量排序，只提高了 0.000133。** 晚间净多命中 16 次，早段却少了 14 次。我们保留了这项实验，没有用它替换线上策略。

| 服务器排序回放 | 早段 | 跨时段 |
| :--- | ---: | ---: |
| 计入准备开销后的计算耗时节省 | **55.8%** | **57.6%** |
| 全部请求 P95 | 109.5 ms | 127.7 ms |
| 加压时触发 Qwen4 的请求 P95 | 146.3 ms | 187.4 ms |

质量评测使用 18,820 条去重请求。测速每组回放 384 条，和每次都调用注意力 LoRA 的方案在同卡对比，准备开销按 14,565 次请求分摊。加压组各触发 160、28 次，后者有一次超过 200 ms。以上为本机 HTTP 排序服务耗时。

[实验设计与负结果](docs/experiments/adaptive-ranking) · [路由实现](tools/qilin_routing/router.py) · [124 维兴趣特征](tools/qilin_routing/interest.py) · [聚合数据](docs/experiments/adaptive-ranking/summary.json)

## 线上推荐 A/B

发现页正在运行 **`rec-sequence-mild-v1`**。浏览器首次访问时按 50/50 分组，之后保持固定。两组共用原序列召回和同一份前百候选，A 用 LambdaRank，B 用新版排序和轻度去重。搜索不参与分流。

- **批量计算**　15,482 个档案中，11,884 个有阅读历史，预先生成两套排序。其余 3,598 个档案共用兜底，单独标记。
- **请求时调整**　B 组根据最近 24 小时的真实可见曝光调整前十，优先减少同一浏览器看过的笔记和当前列表里的相似主题。曝光读取失败时回退 A 组，记录原分组、实际排序和原因。
- **线上看点击率**　首页前十的卡片至少有一半可见时上报曝光，点击可补记曝光，同一浏览器按请求和笔记去重。上方的命中率来自历史日志回放，真实 CTR 要等两组积累足够的访问量才能比较。

[线上实现](src/backend/online/sequence_experiment.py) · [验收与回退](docs/engineering.md#推荐-ab-测试) · [验证记录](docs/experiments/sequence-ab#四线上验收)

<details>
<summary>历史实验 · BERT 与 Qwen4 注意力 LoRA 融合</summary>

在 11,115 条公开请求的离线回放中，只重排 BERT 前十。等权融合后，MRR@10 从 **0.61451** 提高到 **0.62000**，差值的 95% 区间为 [+0.00175, +0.00914]。该实验的候选来自已曝光列表，和从全库开始的端到端指标分开报告。

<img src="docs/images/recommendation-attention.png" width="900" alt="注意力层 LoRA 与 BERT 融合后，MRR@10 比 BERT 高 0.00549。">

使用 59,048 条较早的点击请求微调 Qwen4 最后一个全注意力块的四个投影。输出层 LoRA 单独排序为 0.59187，注意力 LoRA 单独排序为 0.61777。融合后有 1,916 条请求首个点击提前，1,758 条推后。三条候选不足的请求沿用 BERT 排序并计入总分。

[训练与验收](docs/experiments/qwen4-attention-ab.md) · [分流与事件归因](src/backend/online/recommendation_experiment.py) · [部署说明](docs/engineering.md#推荐-ab-测试)

</details>

## 复核实验

克隆仓库后，在根目录运行以下命令。基础检查只需 Python 标准库，无需下载模型、图片和数据集。安装 NumPy 后还会运行特征测试。

```bash
python3 tools/acceptance/verify.py
python3 tools/sequence_ab/verify.py
python3 tools/qilin_ranking/verify.py
python3 tools/qilin_routing/verify.py
python3 src/backend/offline/verify_reading_metrics.py docs/experiments
python3 -m unittest discover -s tools/qilin_routing
```

核验脚本检查同批打分、分组加权、配对差值、命中计数和计算成本。重训依赖 Qilin 原始数据及额外特征，具体输入见各目录说明。

| 想看什么 | 从哪里开始 |
| :--- | :--- |
| 搜索和发现页 | [Vue 前端](src/frontend) · [FastAPI 接口](src/backend/online/api/main.py) · [文本索引](src/backend/online/build_baseline_index.py) |
| 召回与候选筛选 | [阅读历史](src/backend/reading_history_ranking.py) · [滚动召回](docs/experiments/recommendation-rolling-recall.md) · [前百筛选](src/backend/qilin_rolling_admission.py) |
| 排序训练 | [时间切分与蒸馏](tools/qilin_ranking) · [Qwen4 微调](tools/qwen4_click_tuning) · [按需复核](tools/qilin_routing) |

## 数据集与下载

**Qilin** 由小红书和清华大学发布于 SIGIR 2025，包含 **1,983,938 篇笔记、15,482 位用户和 5,006,181 张图片**。交互日志提供了搜索词、近期阅读、当次曝光和点击等记录，可以用来回放搜索和推荐。[论文](https://arxiv.org/html/2503.00501v1) · [官方代码](https://github.com/RED-Search/Qilin) · [Hugging Face 数据卡](https://huggingface.co/datasets/THUIR/Qilin)

| 官方切分 | 训练请求 | 测试请求 |
| :--- | ---: | ---: |
| 搜索 | 44,024 | 6,192 |
| 推荐 | 83,437 | 11,115 |

| 你想做什么 | 需要下载什么 |
| :--- | :--- |
| 先跑一个 CPU 推荐基线 | 约 **63 MiB** 的 `recommendation_train`，放在 `datasets/recommendation_train/`。[直接下载 Parquet](https://huggingface.co/datasets/THUIR/Qilin/resolve/2d79000cef450b99f6423357ce86e5c132d32dd5/recommendation_train/train-00000-of-00001.parquet) · [运行步骤](docs/reading-history.md#用公开数据跑一个-cpu-对照) |
| 启动文本网页 | `notes`、`user_feat`、`search_train` 和 `recommendation_train`，共 8 个 Parquet 文件，约 **1.15 GB**。保留目录结构，放在 `datasets/`。[文件列表](https://huggingface.co/datasets/THUIR/Qilin/tree/2d79000cef450b99f6423357ce86e5c132d32dd5) |
| 复跑公开候选的 BM25 | `notes`、`search_test`、`recommendation_test`，外加官方点击标注。[搜索标注](https://raw.githubusercontent.com/RED-Search/Qilin/299c02667e1dc98dd8e62aa5e13a8e04a9d0363b/datasets/search.test.qrels.csv) · [推荐标注](https://raw.githubusercontent.com/RED-Search/Qilin/299c02667e1dc98dd8e62aa5e13a8e04a9d0363b/datasets/recommendation.test.qrels.csv) · [复跑步骤](docs/reading-history.md#复跑搜索和推荐的字符-bm25) |
| 在网页显示笔记封面 | 下载作者提供的图片包，提取码为 `cyh6`。解压到 `image/`，保留包内的相对路径。[百度网盘](https://pan.baidu.com/s/1OC098qc2seV_FQlEo5ZBlg?pwd=cyh6) · [官方发布说明](https://github.com/RED-Search/Qilin#-news) |

<details>
<summary>下载文本网页需要的四个目录</summary>

安装 Hugging Face 的 `hf` 命令行工具后，在拾页仓库根目录执行。命令固定了数据版本。[官方 CLI 安装说明](https://huggingface.co/docs/huggingface_hub/guides/cli)

```bash
hf download THUIR/Qilin --repo-type dataset \
  --revision 2d79000cef450b99f6423357ce86e5c132d32dd5 --local-dir datasets \
  --include 'notes/*.parquet' --include 'user_feat/*.parquet' \
  --include 'search_train/*.parquet' --include 'recommendation_train/*.parquet'
```

</details>

## 本地运行

准备 **Python 3.10、uv、Node.js 22.16**，把上表的四个文本数据目录放进 `datasets/`，然后在仓库根目录执行。

```bash
uv sync
(cd src/frontend && npm ci && npm run build)

PYTHONPATH=src uv run python -m backend.online.build_baseline_index \
  --data-dir datasets --output outputs/text-baseline.sqlite3

PYTHONPATH=src uv run python -m backend.online.api.main \
  --host 127.0.0.1 --port 18080 --baseline-index outputs/text-baseline.sqlite3
```

打开 [127.0.0.1:18080/login](http://127.0.0.1:18080/login)，选一位用户即可进入发现页。已有文本索引时，可直接执行最后一条命令。[工程指南](docs/engineering.md#运行文本检索网页)

## 引用与许可

使用 Qilin 数据时，请引用 Jia Chen 等人的 *Qilin: A Multimodal Information Retrieval Dataset with APP-level User Sessions*（SIGIR 2025）。[会议论文](https://doi.org/10.1145/3726302.3730279) · [BibTeX](https://github.com/RED-Search/Qilin#citation)

拾页代码采用 MIT 许可。Qilin 数据卡顶部的许可标签为 Apache-2.0，正文的 License 段落写的是 MIT。数据与图片的再分发条款请向发布方确认。[拾页代码许可](LICENSE) · [Qilin 数据卡与许可说明](https://huggingface.co/datasets/THUIR/Qilin#license)
