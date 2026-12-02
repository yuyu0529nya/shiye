<h1 align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/images/showcase-mobile.webp">
    <img src="docs/images/showcase-desktop.webp" width="1100" alt="拾页 Shiye，中文笔记搜索与个性化推荐。公开候选排序 MRR@10 相对 BM25 提升：搜索 3.29%，推荐 8.21%。推荐第二页 P95 耗时下降 24.3%。">
  </picture>
</h1>

<p align="center">
  <a href="#候选排序">候选排序</a> · <a href="#全库搜索">全库搜索</a> · <a href="#全库推荐">全库推荐</a> · <a href="#运行拾页">运行拾页</a>
</p>

拾页在 Qilin 的 **1,983,938 篇笔记**上提供搜索和个性化推荐。输入「成都旅行攻略」可以找路线和住宿，回到发现页可以按近期阅读继续浏览。点开笔记，还可以看到它从召回到最终展示的名次。

## 候选排序

在 **6,192 条搜索请求**和 **11,115 条推荐请求**上，各模型使用相同的公开候选和点击标注。MRR@10 越高，用户点过的第一篇笔记通常排得越靠前。增幅相对同场复跑的字符 BM25 计算。

| 公开候选 | 搜索 MRR@10 | 推荐 MRR@10 |
| --- | ---: | ---: |
| 字符 BM25 | 0.51094 | 0.55581 |
| 拾页 | **0.52774** | **0.60144** |
| 相对提升 | **+3.29%** | **+8.21%** |

<details>
<summary>查看模型对照与 95% 置信区间</summary>

**搜索的收益主要来自语义重排。** BGE 同时读取查询和候选笔记，原模型已达到 0.52771。加入 LoRA 后为 0.52774，两者差异很小。微调版相对 BM25 的 MRR@10 差值为 +0.01680，按请求配对计算的 95% 区间为 +0.00727 至 +0.02617。[搜索对照](docs/experiments/benchmarks/search-reranking.json)

**推荐的微调有额外收益。** 用 18,000 条较早的推荐请求训练 BGE，再把分数加入 LambdaMART 和向量模型的融合排序。融合基线为 0.59361，加入微调模型后为 0.60144。增量的 95% 配对区间为 +0.00253 至 +0.01289。[推荐对照](docs/experiments/benchmarks/recommendation-reranking.json) · [BM25 复测](docs/experiments/bm25.json)

</details>

## 全库搜索

实际搜索要先从近 200 万篇笔记中找候选。下面用同一批 **6,192 条公开查询**观察前 100 篇结果能覆盖多少已知点击，每条查询单独算比例后取平均。

<img src="docs/images/search-recall.svg" width="900" alt="全库搜索 Recall@100：关键词 BM25 为 23.34%，语义向量为 46.24%，融合为 53.70%，后续多路检索加标题扩展为 65.44%。">

前三项来自同一轮召回对照。关键词与语义融合达到 **53.70%**，比单用关键词高 **30.36 个百分点**。第四项是后续完整系统的结果，包含多路召回、排序和标题扩展。[初版全库对照](docs/experiments/benchmarks/catalog-retrieval.json)

单独验证标题扩展时，固定 300 个向量召回名额，只调标题权重。公开查询的 Recall@100 从 **65.3643% 到 65.4394%**，前十 MRR 保持一致。在另外 2,642 条按时间留出的查询上，同一改动从 **66.2706% 到 66.3154%**。[公开查询](docs/experiments/benchmarks/search-title-public.json) · [时间留出](docs/experiments/benchmarks/search-title-holdout.json)

## 全库推荐

按时间回放 **12,516 条请求**，一共有 **4,715 位用户、44,079 个请求内去重的点击目标**。每次从全库选出 100 篇，用请求开始前已经能看到的历史生成榜单。

| 排序策略 | Recall@100 | 前百命中 | 状态 |
| --- | ---: | ---: | --- |
| 稳定版 | 4.8588% | 1,755 | 默认推荐 |
| 优先使用本次请求携带的最近阅读 | **5.0400%** | **1,827** | 离线实验 |
| 保留原前 90 名，最多替换末尾 10 篇 | 4.9669% | 1,788 | 离线实验 |

稳定版在相同输入下，把上一版的 **4.7440% 提到 4.8588%**。进一步优先使用最近阅读，在这批请求上净多找回 **72 次点击**。只动榜尾也多找回 33 次，但在另外留出的 97 条长会话上，命中从 21 次降到 20 次。因此网页继续采用稳定版。这些数字衡量历史点击覆盖，线上点击率仍待 A/B 测试。[稳定版前后对照](docs/experiments/benchmarks/recommendation-holdout.json) · [五种策略与发布判断](docs/reading-history.md)

## 网页里的排序

搜「咖啡」时，《你喝的是几档咖啡》在召回阶段排第 **85**，精排后排第 **3**，页面最终也把它放在第 **3** 位。这次请求跳过了粗排。打开详情就能查看这条路径。

<a href="docs/images/ranking-detail.jpg"><img src="docs/images/ranking-detail.jpg" width="740" alt="一次咖啡搜索的真实笔记详情。召回第 85，精排第 3，最终第 3。"></a>

**连续翻页**复用同一阅读历史的候选。在 64 位用户的 256 对推荐页上，笔记、分数、名次和推荐原因逐项一致。第二页的服务端 P95 从 **14.47 ms 降到 10.95 ms**，降低 **24.3%**。[接口测速](docs/experiments/feed-pages.json) · [发现页原图](docs/images/home.webp) · [搜索页原图](docs/images/search.webp)

## 运行拾页

在仓库根目录运行下面这条命令，即可用 Python 标准库复算五套全库推荐方案的分数。

```bash
python3 src/backend/offline/verify_reading_metrics.py docs/experiments
```

[启动搜索与推荐网页](docs/engineering.md#运行文本检索网页) · [用 63 MiB 公开日志跑 CPU 基线](docs/reading-history.md#用公开数据跑一个-cpu-对照) · [训练与部署](docs/engineering.md#训练与部署)

[Qilin 数据集](https://huggingface.co/datasets/THUIR/Qilin) · [Qilin 论文](https://arxiv.org/abs/2503.00501) · [官方基线代码](https://github.com/RED-Search/Qilin) · [MIT 许可](LICENSE)
