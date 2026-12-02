<h1 align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/images/showcase-mobile.webp">
    <img src="docs/images/showcase-desktop.webp" width="1100" alt="拾页，中文笔记搜索与个性化推荐。和关键词基线相比，搜索和推荐的排序得分分别提高了 3.29% 和 8.21%。推荐第二页的服务端 P95 耗时降低了 24.3%。">
  </picture>
</h1>

拾页是一套基于 Qilin 公开数据集的中文笔记搜索与推荐系统。搜索「成都旅行攻略」时，系统结合关键词和语义，从近 200 万篇小红书笔记中找出路线、住宿和行程。切到发现页，同一个笔记库又能根据用户最近读过的内容，生成个性化推荐。

点开笔记详情，还能看到它的名次是怎么变的。比如在一次「咖啡」搜索中，《你喝的是几档咖啡》第一轮只排到第 85，模型重新打分后，它升到了第 3 位。

<details>
<summary>看这次「咖啡」搜索的截图</summary>

<a href="docs/images/ranking-detail.jpg"><img src="docs/images/ranking-detail.jpg" width="740" alt="笔记详情显示，召回第 85，精排第 3，最终显示在第 3 位。这次搜索跳过了粗排。"></a>

也可以看看[发现页](docs/images/home.webp)和[「成都旅行攻略」的搜索结果](docs/images/search.webp)。

</details>

[数据与下载](#数据集与下载) · [排序效果](#排序效果) · [全库搜索](#全库搜索) · [推荐](#个性化推荐) · [本地运行](#本地运行)

## 排序效果

在 Qilin 的 **6,192 次搜索**和 **11,115 次推荐**测试请求上，字符 BM25 和拾页使用相同的候选笔记与点击标注。搜索模型同时读取查询和笔记内容，推荐模型利用阅读历史判断兴趣。下表的提升幅度以拾页在这批公开候选上复跑的 BM25 为基准。

| 排序方法 | 搜索 MRR@10 | 推荐 MRR@10 |
| --- | ---: | ---: |
| 关键词匹配（BM25） | 0.51094 | 0.55581 |
| 拾页 | **0.52774** | **0.60144** |
| 相对提升 | **3.29%** | **8.21%** |

MRR@10 只看前十名。从榜首往下数，第一篇用户点过的笔记排第 1，这次就得 1 分，排第 3 就得 1/3 分。前十里一篇都没有，就得 0 分。表里列的是平均分。

<details>
<summary>哪些模型带来了提升？</summary>

搜索用 BGE 一起读查询和笔记，再判断两者有多相关。原版 BGE 已经拿到 0.52771 分，微调后是 0.52774 分。这次比 BM25 高出的 0.01680 分，主要来自换用 BGE。[搜索实验](docs/experiments/benchmarks/search-reranking.json) · [BM25 基线](docs/experiments/bm25.json)

推荐用 18,000 条较早的推荐记录微调 BGE，再把它的打分加入原有的排序模型（LambdaMART 和向量模型）。原模型得 0.59361 分，加入微调后的 BGE 得 0.60144 分。两者分差的 95% 置信区间为 +0.00253 至 +0.01289。[推荐实验](docs/experiments/benchmarks/recommendation-reranking.json)

</details>

## 全库搜索

真正搜索时，系统还得先把笔记找出来。我们用同样的 6,192 条查询搜索整个笔记库，看前 100 个结果里有多少篇是用户当时点过的。假设用户当时点过 4 篇，其中 3 篇出现在前 100 名，这次就找回了 75%。把每次搜索的比例取平均，就是 Recall@100。

<img src="docs/images/search-recall.svg" width="900" alt="全库搜索找回的点击比例。关键词匹配为 23.34%，语义向量为 46.24%，两者结合为 53.70%，后续完整搜索系统为 65.44%。">

只按关键词找，能找回 **23.34%**。把字词匹配和意思相近的结果合在一起，同一轮实验就找回了 **53.70%**。图中最后一项 **65.44%** 来自后续的完整搜索系统，它还会参考已找到的笔记标题，补搜可能漏掉的内容。[初版三种方法的对照](docs/experiments/benchmarks/catalog-retrieval.json) · [完整系统的结果](docs/experiments/benchmarks/search-title-public.json)

<details>
<summary>参考笔记标题，能多找回多少？</summary>

我们固定每次向量检索的 300 个名额，只调高笔记标题的权重。前十名的排序得分没变，前 100 名找回的比例从 65.3643% 升到 65.4394%。用另外 2,642 次较晚的搜索检验，同一改动让这个比例从 66.2706% 升到 66.3154%。[公开查询](docs/experiments/benchmarks/search-title-public.json) · [较晚时段的查询](docs/experiments/benchmarks/search-title-holdout.json)

</details>

## 个性化推荐

推荐没有显式查询词。我们按时间回放 **4,715 位用户的 12,516 次推荐请求**，每次只使用当时可见的阅读历史，从全库选出 100 篇，再与用户随后点开的笔记核对。下表的找回比例按请求取平均，命中次数按请求累加。

| 怎么推荐 | 平均找回比例 | 命中次数 |
| --- | ---: | ---: |
| 用已保存的阅读记录（网页默认） | 4.8588% | 1,755 |
| 优先参考刚读过的笔记 | **5.0400%** | **1,827** |
| 保留前 90 篇，只在末尾补入新笔记 | 4.9669% | 1,788 |

优先参考最近阅读的方案比默认版多命中 **72 次**。不过，这批日志已经用于多轮开发。另一种只改榜尾的方案在同一批请求上多命中 33 次，在另外留出的 97 次长会话中，命中却从 21 次降到 20 次。网页因此沿用稳定版。它在相同输入下已将上一版的找回比例从 4.7440% 提到 4.8588%。线上点击率的变化仍需通过 A/B 测试验证。[推荐实验与完整结果](docs/reading-history.md) · [默认版本的对照](docs/experiments/benchmarks/recommendation-holdout.json)

**翻到第二页要等多久？** 阅读记录相同时，服务器可以复用上次找出的候选笔记。在 64 位用户的 256 对推荐页面上核对后，两版给出的笔记和顺序都一样。优化后，95% 的第二页请求在 **10.95 毫秒**内得到服务器响应，原来这个时间是 **14.47 毫秒**。[翻页测速](docs/experiments/feed-pages.json)

## 数据集与下载

Qilin 来自小红书与清华大学研究团队，论文发表于 SIGIR 2025。数据覆盖 **1,983,938 篇笔记、15,482 位用户和 5,006,181 张图片**。搜索与推荐记录包含近期读过的笔记、当次展示的结果以及点击等反馈，因此可以把用户当时看到的内容与后来点开的内容对应起来。[论文与数据说明](https://arxiv.org/html/2503.00501v1) · [官方数据卡](https://huggingface.co/datasets/THUIR/Qilin)

| 官方切分 | 训练请求 | 测试请求 |
| --- | ---: | ---: |
| 搜索 | 44,024 | 6,192 |
| 推荐 | 83,437 | 11,115 |

上面的候选排序使用官方测试集。全库推荐的 **12,516 次请求**则取自推荐训练日志的较晚时段，用来还原每次请求发生时系统能够看到的阅读历史。[官方切分说明](https://github.com/RED-Search/Qilin#dataset-overview) · [拾页的时间切分与评测方法](docs/reading-history.md#全库回放)

按用途下载，可以省去大部分准备工作。

- **跑 CPU 推荐基线**只需要一份约 **63 MiB** 的阅读日志，保存到 `datasets/recommendation_train/` 即可。[直接下载 Parquet 文件](https://huggingface.co/datasets/THUIR/Qilin/resolve/2d79000cef450b99f6423357ce86e5c132d32dd5/recommendation_train/train-00000-of-00001.parquet) · [复跑步骤](docs/reading-history.md#用公开数据跑一个-cpu-对照)
- **启动文本网页**需要 `notes`、`user_feat`、`search_train` 和 `recommendation_train`。这四个目录共 8 个 Parquet 文件，下载量约 **1.15 GB**。保留目录结构，放在仓库根目录的 `datasets/` 下。[Hugging Face 文件目录](https://huggingface.co/datasets/THUIR/Qilin/tree/2d79000cef450b99f6423357ce86e5c132d32dd5)
- **复测公开候选排序**使用 `notes`、`search_test`、`recommendation_test`，以及官方 GitHub 发布的两份相关性标注。标注文件给出每条请求对应的被点击笔记。[搜索标注](https://raw.githubusercontent.com/RED-Search/Qilin/299c02667e1dc98dd8e62aa5e13a8e04a9d0363b/datasets/search.test.qrels.csv) · [推荐标注](https://raw.githubusercontent.com/RED-Search/Qilin/299c02667e1dc98dd8e62aa5e13a8e04a9d0363b/datasets/recommendation.test.qrels.csv) · [BM25 复测步骤](docs/reading-history.md#复跑搜索和推荐的字符-bm25)
- **显示笔记封面**时，再从作者提供的百度网盘下载图片包，提取码为 `cyh6`。解压到仓库根目录的 `image/`，保留包内相对路径。[百度网盘图片包](https://pan.baidu.com/s/1OC098qc2seV_FQlEo5ZBlg?pwd=cyh6) · [作者发布说明](https://github.com/RED-Search/Qilin#-news)

<details>
<summary>用一条命令下载文本网页所需的四个目录</summary>

安装 Hugging Face 的 `hf` 命令行工具后，在拾页仓库根目录执行。这里固定了数据版本，方便复现。[官方 CLI 安装说明](https://huggingface.co/docs/huggingface_hub/guides/cli)

```bash
hf download THUIR/Qilin --repo-type dataset \
  --revision 2d79000cef450b99f6423357ce86e5c132d32dd5 --local-dir datasets \
  --include 'notes/*.parquet' --include 'user_feat/*.parquet' \
  --include 'search_train/*.parquet' --include 'recommendation_train/*.parquet'
```

</details>

## 本地运行

**体验网页**时，先用上面的四个数据目录构建 SQLite 索引，再启动 FastAPI 和 Vue 页面。文本版支持 BM25 搜索和基于阅读记录的推荐。复现全库模型版还需准备对应的向量索引和排序权重。[网页启动指南](docs/engineering.md#运行文本检索网页) · [训练与部署](docs/engineering.md#训练与部署)

**想核对分数**，在仓库根目录运行下面这条命令。仓库里附有汇总好的命中记录，用 Python 标准库就能重新算出五种推荐方法的分数。

```bash
python3 src/backend/offline/verify_reading_metrics.py docs/experiments
```

## 引用与许可

使用 Qilin 开展研究时，可引用 Jia Chen 等人的论文 *Qilin: A Multimodal Information Retrieval Dataset with APP-level User Sessions*（SIGIR 2025）。[会议论文与 DOI](https://doi.org/10.1145/3726302.3730279) · [公开全文](https://arxiv.org/abs/2503.00501) · [作者提供的 BibTeX](https://github.com/RED-Search/Qilin#citation)

拾页代码采用 MIT 许可。Qilin 数据卡顶部的许可标签为 Apache-2.0，正文的 License 段落写的是 MIT。数据与图片的再分发条款应以发布方确认为准。[拾页代码许可](LICENSE) · [Qilin 数据卡与许可说明](https://huggingface.co/datasets/THUIR/Qilin#license)
