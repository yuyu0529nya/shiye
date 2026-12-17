<h1 align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/images/showcase-mobile.webp">
    <img src="docs/images/showcase-desktop.webp" width="1100" alt="拾页 Shiye，中文笔记搜索与个性化推荐。封面展示早期排序对照和推荐翻页测速。">
  </picture>
</h1>

<p align="center">
  <a href="#排序效果">实测结果</a> · <a href="docs/experiments/ranking-20261217">实验档案</a> · <a href="#网页演示">网页演示</a> · <a href="#线上推荐-ab">线上 A/B</a> · <a href="#数据集与下载">数据下载</a> · <a href="#本地运行">本地运行</a>
</p>

**拾页**是一个中文笔记搜索与个性化推荐系统。输入「成都旅行攻略」，可以搜索路线、住宿和行程。切到发现页，系统会根据最近读过的笔记推荐内容。点开详情页，还能查看一篇笔记从召回到精排的名次。

## 排序效果

### 推荐排序 · 全部曝光候选

**在 11,115 次推荐请求中，拾页的多模型组合取得 MRR@10 0.64606、MAP@10 0.52219。** 每种方法都为同一次请求里展示过的全部笔记打分，允许原来排在十名以后的笔记进入前十。

| 离线方案 | MRR@10 | MAP@10 |
| :--- | ---: | ---: |
| DIEN 适配版 | 0.63662 | 0.51338 |
| DCNMix 加入兴趣匹配特征 | 0.63814 | 0.51276 |
| 拾页 · 图文序列联合排序 | 0.64420 | 0.52036 |
| 拾页 · 按时间分段蒸馏 | **0.64621** | 0.52123 |
| 拾页 · 多模型组合 | 0.64606 | **0.52219** |

与表中的 DCNMix 相比，多模型组合的 MRR 和 MAP 分别相对提高 **1.24%** 和 **1.84%**。与拾页原版相比，组合让 586 次请求的第一名从未命中变为命中，也让 559 次从命中变为未命中。两项指标的增益仍有不确定性，这一版只用于离线研究。

[实验设计与负结果](docs/experiments/ranking-20261217) · [完整分数](docs/experiments/ranking-20261217/scores.csv) · [核心训练代码](tools/qilin_ranking)

### 推荐 A/B · 只重排 BERT 前十

线上 A/B 使用另一套策略。下表是两个版本和相关对照在同一批 **11,115 条 Qilin 公开推荐请求**上的离线回放，只调整 BERT 前十名的顺序。BERT 与注意力 LoRA 等权融合后，MRR@10 比 BERT 高 **0.00549**，95% 差值区间为 **[+0.00175, +0.00914]**。[完整评测与复跑](docs/experiments/qwen4-attention-ab.md)

<a href="docs/experiments/qwen4-attention-ab.md"><img src="docs/images/recommendation-attention.png" width="900" alt="Qilin 公开推荐重排共 11,115 条请求。BERT 的 MRR@10 为 0.61451，BERT 与注意力 LoRA 等权融合为 0.62000。图中对比两种排序相对 BERT 的分差及 95% 区间。"></a>

| 方案 | MRR@10 | 比 BERT |
| :--- | ---: | ---: |
| 中文 BERT | 0.61451 | — |
| Qwen4 输出层 LoRA | 0.59187 | −0.02264 |
| Qwen4 注意力 LoRA | 0.61777 | +0.00326 |
| **BERT + 注意力 LoRA** | **0.62000** | **+0.00549** |

微调使用 **59,048 条有点击监督的早期请求**，只在 Qwen4 最后一个全注意力块的四个投影上加 LoRA。单独用注意力版排序比输出层版高 **0.02590**，相对 BERT 的差值区间跨过零。等权融合版在测试中让 **1,916** 条请求的首个点击提前，也让 **1,758** 条请求的首个点击推后。[原始汇总](docs/experiments/benchmarks/qwen4-attention.json)

### 搜索和推荐的其他结果

| 任务 | 测试请求 | 同口径对照 | 拾页实验结果 |
| :--- | ---: | :--- | :--- |
| 搜索重排 · MRR@10 | 6,192 | 复跑 BM25 · 0.51094 | **0.53656** · BGE + Qwen3-VL 8B 图文融合 |
| 全库搜索 · Recall@100 | 6,192 | 关键词检索 · 23.34% | **65.44%** · 关键词、语义检索和标题扩展 |
| 全库推荐 · Recall@100 | 11,115 | Qwen + CLIP 内容融合 · 5.8227% | **6.2527%** · 近期点击召回与学习式准入 |

**MRR@10** 看第一篇点过的笔记排多靠前。排第 1 得 1 分，排第 3 得 1/3 分，前十没有命中得 0 分。**MAP@10** 也计入后续命中。**Recall@100** 看用户点过的笔记有多少进入前 100。候选重排用官方候选做对照，全库召回从笔记库找候选。

<details>
<summary>封面图片带来了什么</summary>

<img src="docs/images/cover-reranking-results.png" width="900" alt="封面重排配对实验。搜索加入候选封面 MRR@10 提高 0.00305，较晚推荐加入候选封面提高 0.00346，进一步加入历史封面的置信区间跨零。">

搜索给 Qwen3-VL 加上候选笔记封面，MRR@10 从 **0.53350** 到 **0.53656**。较晚时段的推荐中，给 BGE 加入图文模型的候选封面打分，分数从 **0.58621** 到 **0.58967**。再加入已读笔记的封面，分数到 0.59103，额外增益的置信区间跨零。当前上线的注意力 LoRA 实验使用笔记文字与阅读历史。[多模态评测](docs/experiments/multimodal-evaluation.md)

</details>

<details>
<summary>Qilin 论文基线复跑</summary>

在官方文件的前 1,000 条请求上，搜索 DCN-V2 复跑 **0.55020**，论文为 0.5600。推荐 Qwen2-VL-7B 图文版复跑 **0.63111**，论文为 0.6394，同批 BERT 为 0.62162。上面的 **0.62000** 来自完整的 11,115 条推荐请求。[同批对照与复跑命令](docs/experiments/qilin-baseline-comparison.md)

</details>

## 网页演示

在「咖啡」搜索中，**《你喝的是几档咖啡》从召回第 85 位升到了精排第 3 位**。点开详情就能看到各阶段名次，知道是哪一步把它排到了前面。

<a href="docs/images/ranking-detail.jpg"><img src="docs/images/ranking-detail.jpg" width="820" alt="拾页笔记详情页。咖啡笔记的召回名次为 85，精排名次和最终位置均为 3。"></a>

[发现页截图](docs/images/home.webp) · [「成都旅行攻略」搜索截图](docs/images/search.webp)

### 线上推荐 A/B

发现页把浏览器稳定地分到两组，两组使用同一批候选。A 组按 BERT 排序，B 组等权融合 BERT 与注意力 LoRA。LoRA 服务不可用时，B 组沿用 BERT 顺序，事件会标记原分组与实际使用的排序。

卡片至少一半进入视窗时上报曝光。点击关联到同一请求中的同一篇笔记，重复上报只记一次。上线前用隔离数据库和浏览器走过分流、曝光、点击与回退流程。上线验收时两组正式曝光和点击均为 0，线上 CTR 待真实流量评估。[部署和事件统计](docs/engineering.md#推荐-ab-测试) · [验收记录](docs/experiments/qwen4-attention-ab.md#线上验收)

## 搜索与推荐怎么做

| 环节 | 搜索 | 个性化推荐 |
| :--- | :--- | :--- |
| 理解需求 | 用搜索词和它的语义表示用户需求 | 用最近阅读过的笔记构建兴趣 |
| 找候选 | 合并关键词与向量检索，用命中笔记的标题补搜 | 合并阅读转移、内容相似候选和近期点击 |
| 决定顺序 | BGE 给查询与笔记打分，图文实验融合 Qwen3-VL | 中文 BERT 先排序，注意力 LoRA 根据兴趣、历史与正文对前十重新打分 |
| 展示与反馈 | 展示结果及各阶段名次 | 发现页、翻页缓存、曝光点击归因与分组统计 |

**全库搜索**先把关键词与语义检索合并，前百召回率从 **23.34%** 提到 **53.70%**。标题补搜和排序权重调优后，完整方案达到 **65.44%**。[召回汇总](docs/experiments/benchmarks/catalog-retrieval.json) · [标题实验](docs/experiments/benchmarks/search-title-public.json)

**全库推荐**用请求前的点击找新笔记，再让学习式模型决定哪些候选可以进前百。公开集从 **6.0078%** 到 **6.2527%**，净增 127 次命中。另一批 12,516 条较晚请求单独评估池外候选，同一版本从 **1.8923%** 到 **1.9843%**。[完整对照](docs/experiments/recommendation-rolling-recall.md)

**翻页**按阅读历史复用候选。在 64 位用户、256 对页面的测试里，页面内容和顺序一致，第二页服务端 P95 由 **14.47 ms** 降到 **10.95 ms**。[性能记录](docs/experiments/feed-pages.json)

[工程指南](docs/engineering.md) · [阅读历史推荐](docs/reading-history.md) · [排序基线与复跑](docs/experiments/qilin-baseline-comparison.md)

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

`python3 src/backend/offline/verify_reading_metrics.py docs/experiments` 可用 Python 标准库从仓库内的聚合记录重新计算五种已有推荐方法的分数。[推荐复算说明](docs/reading-history.md)

## 引用与许可

使用 Qilin 数据时，请引用 Jia Chen 等人的 *Qilin: A Multimodal Information Retrieval Dataset with APP-level User Sessions*（SIGIR 2025）。[会议论文](https://doi.org/10.1145/3726302.3730279) · [BibTeX](https://github.com/RED-Search/Qilin#citation)

拾页代码采用 MIT 许可。Qilin 数据卡顶部的许可标签为 Apache-2.0，正文的 License 段落写的是 MIT。数据与图片的再分发条款请向发布方确认。[拾页代码许可](LICENSE) · [Qilin 数据卡与许可说明](https://huggingface.co/datasets/THUIR/Qilin#license)
