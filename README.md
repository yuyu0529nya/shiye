<h1 align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/images/showcase-mobile.webp">
    <img src="docs/images/showcase-desktop.webp" width="1100" alt="拾页 Shiye，中文笔记搜索与个性化推荐。原版封面展示了相对关键词基线的排序提升，以及推荐翻页测速。">
  </picture>
</h1>

<p align="center">
  <a href="#排序效果">实测结果</a> · <a href="#网页演示">网页演示</a> · <a href="#搜索与推荐怎么做">系统设计</a> · <a href="#数据集与下载">数据下载</a> · <a href="#本地运行">本地运行</a>
</p>

**拾页**把近 **200 万篇小红书笔记**做成了一个可以搜索、浏览和查看推荐的中文内容库。输入「成都旅行攻略」，可以按关键词和语义找路线、住宿和行程。切到发现页，同一个笔记库会根据用户最近的阅读记录生成推荐。点开笔记，还能看到它从召回到精排的名次。

## 排序效果

我们用 Qilin 的公开点击记录做回放。**全库召回**测前 100 篇能找回多少用户点过的笔记。**候选重排**给官方已经提供的候选重新打分，测用户点过的第一篇能排多靠前。

| 评测 | 测试请求 | 对照 | 拾页实验结果 |
| :--- | ---: | :--- | :--- |
| 搜索重排 · MRR@10 | 6,192 | 复跑 BM25 · 0.51094 | **0.53656** · BGE + Qwen3-VL 8B 图文融合 |
| 推荐重排 · MRR@10 | 11,115 | 复跑 BM25 · 0.55581 | **0.61451** · 中文 BERT 交叉编码重排 |
| 全库搜索 · Recall@100 | 6,192 | 关键词检索 · 23.34% | **65.44%** · 关键词、语义检索和标题扩展 |
| 全库推荐 · Recall@100 | 11,115 | Qwen + CLIP 内容融合 · 5.8227% | **6.2527%** · 近期点击召回与学习式准入 |

MRR@10 只看前十名。第 1 名就是用户点过的笔记，这次得 1 分。第一篇点过的笔记排第 3，就得 1/3 分。Recall@100 衡量找回的比例，例如用户点过 4 篇，前 100 篇里有 3 篇，就记作 75%。两项分数都按请求取平均。

### 封面图片带来了什么

<img src="docs/images/cover-reranking-results.png" width="900" alt="封面重排配对实验。搜索加入候选封面 MRR@10 提高 0.00305，较晚推荐相对 BGE 加入候选封面提高 0.00346，推荐进一步加入历史封面提高 0.00136，最后一项的 95% 区间跨过零。">

搜索中，给 Qwen3-VL 加上候选笔记封面，**0.53350 → 0.53656**。较晚时段的推荐中，给 BGE 加上图文模型的候选封面打分，**0.58621 → 0.58967**。让模型继续看用户读过的笔记封面，分数还能到 0.59103，这一步的置信区间跨过零，还需要新样本验证。

表中结果来自离线研究。从仓库启动的文本网页可以体验 BM25 搜索、基于阅读记录的推荐和排序详情。论文对照、模型配比及置信区间见[多模态评测记录](docs/experiments/multimodal-evaluation.md)。

把推荐重排换成在 Qilin 点击记录上重训的中文 BERT，完整公开集的 MRR@10 从 **0.60388 提到 0.61451**。先用 BGE 排序，只给前十篇候选跑 BERT，分数也能达到 **0.61263**，每次需要打分的候选平均从 16.14 篇降到 7.61 篇。[同候选对照与性能测试](docs/experiments/qilin-baseline-comparison.md)

### Qilin 论文基线复跑

取官方文件的前 1,000 条请求，在固定候选上重算 MRR@10，并列出论文参考值。

| 公开方法 | 拾页复跑 | 论文参考 |
| :--- | ---: | ---: |
| 搜索 DCN-V2，使用公开中文 BERT 向量 | 0.55020 | 0.5600 |
| 推荐 Qwen2-VL-7B，使用候选与历史封面 | **0.63111** | 0.6394 |

使用 59,048 条请求完成训练后，7B 在前 1,000 条官方请求上从 **0.59535** 提升到 **0.63111**，距论文参考 **0.6394** 差 **0.00829**。同场 BERT 为 **0.62162**，两者分差的置信区间跨零。较广范围的验证继续支持使用两轮 BERT。[完整结果、输入对照与复跑命令](docs/experiments/qilin-baseline-comparison.md)

## 网页演示

在「咖啡」搜索中，**《你喝的是几档咖啡》从召回第 85 位升到了精排第 3 位**。详情页把每个阶段的名次放在同一处，方便核对是哪一步改变了结果。

<a href="docs/images/ranking-detail.jpg"><img src="docs/images/ranking-detail.jpg" width="820" alt="拾页笔记详情页。咖啡笔记的召回名次为 85，精排名次和最终位置均为 3。"></a>

[发现页截图](docs/images/home.webp) · [「成都旅行攻略」搜索截图](docs/images/search.webp)

发现页支持推荐 A/B 测试。A 组沿用原排序，B 组用 BERT 重排同一批候选的前十条。曝光和点击按同一次推荐归因，可以按组统计点击率。[启动方式与统计口径](docs/engineering.md#推荐-ab-测试)

## 搜索与推荐怎么做

| 环节 | 搜索 | 个性化推荐 |
| :--- | :--- | :--- |
| 理解需求 | 读取查询词及其语义 | 用近期阅读记录提取兴趣 |
| 找候选 | 合并关键词和向量检索，用命中笔记的标题补搜 | 合并阅读转移与语义相似候选，离线实验加入近期点击或独立封面召回 |
| 决定顺序 | BGE 对查询和笔记打分，图文实验再融合 Qwen3-VL | 用候选和阅读历史判断相关性，再检验候选封面与历史封面的贡献 |
| 展示结果 | 给出搜索结果和各排序阶段的名次 | 提供发现页和翻页，复用相同阅读记录生成的候选 |

[在线服务、训练与部署](docs/engineering.md) · [阅读历史与推荐实验](docs/reading-history.md)

### 全库搜索

<img src="docs/images/search-recall.svg" width="900" alt="同为全库搜索。初版关键词找回 23.34%，语义向量找回 46.24%，两者结合找回 53.70%。后续完整系统找回 65.44%。">

初版把关键词和语义候选合并后，找回比例从 **23.34%** 提到 **53.70%**。后续完整方案达到 **65.44%**。在后续方案内固定向量检索的 300 个名额，只调高标题权重，公开集从 65.3643% 升到 65.4394%，较晚的 2,642 次查询从 66.2706% 升到 66.3154%。[初版三路对照](docs/experiments/benchmarks/catalog-retrieval.json) · [公开集标题实验](docs/experiments/benchmarks/search-title-public.json) · [较晚查询](docs/experiments/benchmarks/search-title-holdout.json)

### 个性化推荐

**用近期点击找新笔记，再按阅读兴趣挑选。** 新增一路从请求发生前的点击中找候选，用 Qwen 向量比较它们与已读笔记的相似度。有历史的请求最多补入 5 篇，最终仍返回 100 篇，前十名保留原顺序。

公开集前百 **新增 181 次真实点击，也丢失了 57 次原有命中，净增 124 次**。在另一批 12,516 次较晚请求中，只从原候选池外补结果，Recall@100 从 **1.8154% 提到 1.8923%**，净增 38 次。两组都通过独立复算。直接补热门笔记和拼接阅读标题的方案也做了对照。[完整评测、失败对照与汇总数据](docs/experiments/recommendation-rolling-recall.md)

在这条召回路线上加入学习式准入后，公开集 Recall@100 从 **6.0078% 提到 6.2527%**，净增 127 次命中。较晚集的池外补充召回从 **1.8923% 提到 1.9843%**，净增 51 次。模型用语义相似度和近期活动决定哪些候选进入前百，并保留原前十顺序。对官方搜索 DCN、推荐中文 BERT 和低延迟重排的同场测试也已记录。[本轮搜推评测](docs/experiments/qilin-baseline-comparison.md)

另一路用近期已读笔记的图片，从 **107 万余篇有封面的笔记**里找图像相似的候选。在固定 Qwen + CLIP 融合上，公开集从 **5.7255% 提到 5.8011%**，多命中 12 次。在更强的内容融合上，额外加封面的收益还需要验证。[封面召回对照](docs/experiments/multimodal-evaluation.md#全库推荐召回)

网页服务按阅读记录复用翻页候选。在 64 位用户的 256 对页面上，两版的内容和顺序一致，第二页的服务端 P95 耗时由 **14.47 ms 降到 10.95 ms**。这意味着测试中的 95% 第二页请求在约 11 毫秒内完成服务端处理。[翻页测速](docs/experiments/feed-pages.json)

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
