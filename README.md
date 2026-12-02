# 拾页 Shiye

拾页是一个中文笔记搜索与推荐系统，使用 Qilin 公开的小红书笔记和点击记录。搜「成都旅行攻略」，可以找到路线和住宿笔记。打开「发现」页，系统会根据最近读过的内容推荐下一篇。

[运行网页](docs/engineering.md#运行文本检索网页) · [搜索截图](docs/images/search.webp) · [推荐截图](docs/images/home.webp) · [实验记录](docs/benchmarks.md)

<p align="center">
<picture>
  <source media="(max-width: 600px)" srcset="docs/images/system-mobile.svg">
  <img src="docs/images/system-desktop.svg" width="1040" alt="拾页架构。搜索用关键词和语义找候选，再用 LambdaMART 与 BGE 排序。推荐从阅读历史和近期热门笔记找候选，结合互动特征排序。两条链路共用 FastAPI 和 Vue 3。全库搜索和默认推荐的 Recall@100 分别为 65.44% 和 4.86%，推荐第二页的服务端 P95 为 10.95 毫秒。">
</picture>
</p>

在一次「咖啡」搜索中，《你喝的是几档咖啡》在第一轮筛选里排第 **85**，重新打分后升到第 **3**。笔记详情保留了每一步的名次，可以直接查看这一条结果是怎么排出来的。[查看这次搜索的排序记录](docs/images/ranking-detail.jpg)

## 搜索和推荐的效果

**从全库找笔记。** 在 6,192 次搜索中，只用关键词时，用户点过的笔记平均有 **23.34%** 进入前 100 名。关键词和语义检索合用，找回比例达到 **53.70%**。图中的 **65.44%** 是后续完整搜索系统的成绩，还用到了排序和标题扩展。这里的找回比例是逐次计算再取平均，也就是 Recall@100。[全库搜索实验](docs/benchmarks.md#全库搜索)

**给同一组笔记排序。** 在 6,192 次搜索和 11,115 次推荐中，两种方法都给相同的候选笔记排序。用户点过的笔记越早出现在前十名，MRR@10 得分越高。

| MRR@10 | 搜索 | 推荐 |
| --- | ---: | ---: |
| 关键词基线（BM25） | 0.51094 | 0.55581 |
| 拾页 | **0.52774** | **0.60144** |
| 相对提升 | +3.29% | +8.21% |

**最近读过的笔记该占多大分量？** 回放 12,516 次历史请求时，优先考虑刚读过的笔记，前 100 名比默认版多找回了 **72 次点击**（1,755 → 1,827）。不过，这批数据已经试过多轮方案。按用户重新抽样后，还不能确定换一批人也有提升，网页因此继续用稳定版。[推荐实验与发布判断](docs/reading-history.md)

## 运行与复现

体验网页可以从 [SQLite 文本版启动指南](docs/engineering.md#运行文本检索网页)开始。它用 BM25 搜索，用阅读记录推荐笔记。图中模型版所需的向量索引和排序权重需另外准备。

在仓库根目录运行以下命令，Python 会用随仓库提供的汇总记录复算五种推荐策略的分数。想从原始点击记录开始，也可以用 63 MiB 的公开日志在 CPU 上训练基线。[CPU 实验步骤](docs/reading-history.md#用公开数据跑一个-cpu-对照)

```bash
python3 src/backend/offline/verify_reading_metrics.py docs/experiments
```

[工程指南](docs/engineering.md) · [Qilin 数据集](https://huggingface.co/datasets/THUIR/Qilin) · [官方基线](https://github.com/RED-Search/Qilin) · [论文](https://arxiv.org/abs/2503.00501) · [MIT 许可](LICENSE)
