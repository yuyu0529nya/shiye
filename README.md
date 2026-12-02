<h1 align="center">
  <img src="docs/images/cover.svg" width="1200" alt="拾页 Shiye · 中文笔记搜索与个性化推荐">
</h1>

<p align="center">
  <a href="#产品预览">产品预览</a> · <a href="#实验结果">实验结果</a> · <a href="#快速开始">快速开始</a> · <a href="docs/engineering.md">工程指南</a>
</p>

搜「成都旅行攻略」，能找到路线和游记。回到发现页，可以按所选用户的阅读兴趣继续浏览。搜索和推荐共用 Qilin 的 **1,983,938 篇笔记**。点开详情，还能看到一篇笔记是怎样排到你面前的。

## 产品预览

<p align="center">
  <a href="docs/images/home.webp"><img src="docs/images/home.webp" width="380" alt="发现页，根据用户近期兴趣推荐咖啡和生活方式笔记"></a>
  <a href="docs/images/search.webp"><img src="docs/images/search.webp" width="380" alt="搜索页，成都旅行攻略的路线、住宿和行程笔记"></a>
</p>

发现页和「成都旅行攻略」搜索结果均截自服务预览，点击可看原图。[话题推荐演示](docs/images/home-topics.webp) · [最近行为演示](docs/images/activity.webp)

- **搜索**先用关键词和语义向量找候选，再把更贴合查询的笔记排到前面。
- **推荐**用近期阅读寻找相关笔记，结合训练期的笔记转移与热门统计生成候选。详情页展示本次请求记录的召回、粗排、精排和最终名次。

## 实验结果

| 评测任务 | 请求数 | 指标 | 结果 |
| --- | ---: | --- | ---: |
| 搜索 · 公开候选上用 BM25 排序 | 6,192 | MRR@10 | **0.51094** |
| 推荐 · 公开候选上用 BM25 排序 | 11,115 | MRR@10 | **0.55581** |
| 推荐 · 稳定版从全库找笔记 | 12,516 | Recall@100 | **4.8588%** |

前两行看第一篇被点击的笔记在前十里排得多靠前。最后一行按时间回放，逐次计算前百找回了该请求多少比例的已知点击，再对请求取平均。[BM25 复测记录](docs/experiments/bm25.json) · [全库评测口径](docs/reading-history.md#全库回放)

**刚读过的笔记，应该多大程度影响下一屏？** 在相同的 12,516 条请求上，优先使用最近阅读后，前百多找回 72 次点击。把替换限制在最后十个位置时，前 90 名保持一致，仍多找回 33 次。但在另外留出的 97 条长会话中，榜尾方案从命中 21 次降到 20 次，因此默认推荐继续采用稳定版。[五种排序方案与发布判断](docs/reading-history.md)

**翻页也做了逐项对照。** 缓存相同阅读历史的候选后，518,058 个候选的笔记、分数和来源逐项相同。接口对照中，推荐第二页的 P95 耗时从 **14.47 ms** 降至 **10.95 ms**。[接口测速记录](docs/experiments/feed-pages.json)

## 快速开始

克隆仓库后，在根目录运行下面这条命令。它只用 Python 标准库，就能从仓库附带的汇总计数复算五套推荐方案的命中数和分数。

```bash
python3 src/backend/offline/verify_reading_metrics.py docs/experiments
```

| 想做什么 | 从这里开始 |
| --- | --- |
| 在浏览器中搜索和刷推荐 | [构建 SQLite 索引并启动网页](docs/engineering.md#运行文本检索网页) |
| 用原始点击日志复跑实验 | [下载约 63 MiB 的公开日志，在 CPU 上训练并回放](docs/reading-history.md#用公开数据跑一个-cpu-对照) |
| 了解模型如何训练和上线 | [多路召回、排序与服务部署](docs/engineering.md#训练与部署) |

数据来自 [Qilin 数据集](https://huggingface.co/datasets/THUIR/Qilin)。官方提供[论文](https://arxiv.org/abs/2503.00501)和[参考实现](https://github.com/RED-Search/Qilin)。拾页代码采用 [MIT 许可](LICENSE)。
