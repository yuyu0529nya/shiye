<h1 align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/images/showcase-mobile.webp">
    <img src="docs/images/showcase-desktop.webp" width="1100" alt="拾页，中文笔记搜索与个性化推荐。和关键词基线相比，搜索和推荐的排序得分分别提高了 3.29% 和 8.21%。推荐第二页的服务端 P95 耗时降低了 24.3%。">
  </picture>
</h1>

拾页是一个中文笔记网站，收录了 Qilin 公开数据集里的近 200 万篇小红书笔记。想去成都玩两天，可以搜「成都旅行攻略」，看看别人怎么安排行程、选住处。发现页会根据最近的阅读记录推荐笔记。你可以切换用户，看看不同的人会刷到什么。

点开笔记详情，还能看到它的名次是怎么变的。比如在一次「咖啡」搜索中，《你喝的是几档咖啡》第一轮只排到第 85，模型重新打分后，它升到了第 3 位。

<details>
<summary>看这次「咖啡」搜索的截图</summary>

<a href="docs/images/ranking-detail.jpg"><img src="docs/images/ranking-detail.jpg" width="740" alt="笔记详情显示，召回第 85，精排第 3，最终显示在第 3 位。这次搜索跳过了粗排。"></a>

也可以看看[发现页](docs/images/home.webp)和[「成都旅行攻略」的搜索结果](docs/images/search.webp)。

</details>

[排序效果](#排序效果) · [全库搜索](#全库搜索) · [个性化推荐](#个性化推荐) · [本地运行](#本地运行)

## 排序效果

给两种方法同一组笔记，看谁能把用户点过的内容排得更靠前。一种按字词匹配打分（BM25），另一种用拾页的模型打分。我们比较了 **6,192 次搜索**和 **11,115 次推荐**。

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

推荐时，用户没有输入搜索词。我们按时间重放 **4,715 位用户的 12,516 次推荐请求**。每次只看当时已经知道的阅读记录，从全库挑出 100 篇，再和用户随后点开的笔记核对。

| 怎么推荐 | 平均找回比例 | 命中次数 |
| --- | ---: | ---: |
| 用已保存的阅读记录（网页默认） | 4.8588% | 1,755 |
| 优先参考刚读过的笔记 | **5.0400%** | **1,827** |
| 保留前 90 篇，只在末尾补入新笔记 | 4.9669% | 1,788 |

优先参考刚读过的笔记，多命中了 **72 次**。这个结果来自已经用过多轮的历史数据。只改最后十个位置的方案在这里也多命中 33 次，可换到另外留出的 97 次长会话，命中就从 21 次降到了 20 次。我们因此保留了网页现有的推荐方式。它在同一批请求上已把找回比例从 4.7440% 提到 4.8588%。实际用户会不会多点，还要靠线上实验验证。[推荐实验与完整结果](docs/reading-history.md) · [默认版本的对照](docs/experiments/benchmarks/recommendation-holdout.json)

**翻到第二页要等多久？** 阅读记录相同时，服务器可以复用上次找出的候选笔记。在 64 位用户的 256 对推荐页面上核对后，两版给出的笔记和顺序都一样。优化后，95% 的第二页请求在 **10.95 毫秒**内得到服务器响应，原来这个时间是 **14.47 毫秒**。[翻页测速](docs/experiments/feed-pages.json)

## 本地运行

**想逛网页**，先按指南下载笔记、建立索引，再启动服务。在浏览器里选一位用户，就可以开始搜索和看推荐。[网页启动指南](docs/engineering.md#运行文本检索网页)

**想核对分数**，在仓库根目录运行下面这条命令。仓库里附有汇总好的命中记录，用 Python 标准库就能重新算出五种推荐方法的分数。

```bash
python3 src/backend/offline/verify_reading_metrics.py docs/experiments
```

也可以下载一份约 63 MiB 的公开阅读日志，在 CPU 上从头训练一个推荐基线。[CPU 实验步骤](docs/reading-history.md#用公开数据跑一个-cpu-对照) · [训练与部署](docs/engineering.md#训练与部署)

[Qilin 数据集](https://huggingface.co/datasets/THUIR/Qilin) · [Qilin 论文](https://arxiv.org/abs/2503.00501) · [官方基线代码](https://github.com/RED-Search/Qilin) · [MIT 许可](LICENSE)
