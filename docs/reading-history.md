# 最近阅读怎样进入推荐榜单

用户刚读过几篇新笔记，服务器保存的历史可能还没有这几条。拾页比较了三种用法：更新召回模型的输入、融合两份榜单、只在末尾补入少量新笔记。目标是前百多找回真实点击，也让用户打开首页时看到合适的笔记。

## 全库回放

目录中有 1,983,938 篇笔记。常规留出集有 12,516 条请求、4,715 位用户、44,079 个请求内去重的点击目标。每条请求只使用开始前已完成的历史，加上日志随本次请求提供的近期阅读列表。对照组和实验组使用相同的训练权重、点击标签和冷启动策略。

| 如何使用最近阅读 | 前百命中 | Recall@100 | MRR@10 |
| --- | ---: | ---: | ---: |
| 服务器原有历史 | 1,755 | 4.8588% | 0.009201 |
| 把最近阅读放在原历史前面，重跑同一条推荐链 | **1,827** | **5.0400%** | **0.009819** |
| 新旧历史各取一篇，交替构建模型输入 | 1,787 | 4.9312% | 0.009669 |
| 保留原前十，从第 11 名开始交替选取两个榜单的笔记 | 1,799 | 4.9800% | 0.009201 |
| 保留原前九十，最多用十篇新笔记替换榜尾 | 1,788 | 4.9669% | 0.009201 |

后两种方法使用服务器历史和请求历史各生成一份前百榜单，最多读取 200 个位置，最终返回 100 篇。两份历史相同时可复用结果。在新旧历史交替的方案中，同一请求只运行一次模型。榜尾方案从新版前 30 名里挑出原前百没有的笔记，按新榜顺序换入。五种方案共用同一批请求。 [排序实现](../src/backend/reading_history_ranking.py) · [逐组结果](experiments/ranking-results.json)

**为什么保留稳定排序。** 限制在榜尾换入后，常规组净多找回 33 次点击。按用户成对抽样 1,000 次，Recall@100 提升 0.1081 个百分点，95% 区间为 +0.0276 至 +0.1916 个百分点。前 90 个位置逐请求一致。不过，在不同时间开始、跨过原留出分界的长请求里，收益没有稳定出现。

| 跨时段请求 | 原榜 → 榜尾方案的前百命中 | 原榜 → 榜尾方案的 Recall@100 |
| --- | ---: | ---: |
| 较早实验已用的 214 条 | 45 → 46 | 5.5835% → 5.4832% |
| 首轮融合新留出的 108 条 | 15 → 15 | 2.3614% → 2.3614% |
| 榜尾方案新留出的 97 条 | 21 → 20 | 5.4097% → 5.2036% |

命中数按请求累加，Recall@100 则先除以每条请求自己的点击数，再对请求取平均。两者有时方向不同。新增的两组剔除了先前边界实验中的用户和重复点击事件，分别从原日志独立提取两次，比对了整份榜单的指纹。这些数据来自同一批日志，常规组已用于多轮开发。长会话组的用户仍可能出现在常规组中。实验版保留为离线方法，网页继续使用稳定排序。 [首轮判定条件](experiments/reading-fusion-protocol.json) · [榜尾判定条件](experiments/tail-admission-protocol.json) · [榜尾结果与指纹](experiments/tail-results.json)

### 无需下载数据即可复核表中分数

12,516 条请求按“点击目标数、各模型命中数、首次命中名次”汇总成 689 种组合。表里没有用户标识和笔记编号。用 Python 标准库可以复算上表五种方法的命中数、Recall@100 和 MRR@10。按用户抽样的区间记录在实验结果中。 [汇总计数](experiments/position-counts.tsv)

```bash
python3 src/backend/offline/verify_reading_metrics.py docs/experiments
```

## 用公开数据跑一个 CPU 对照

下面的实验只需要一个约 63 MiB 的 Qilin Parquet 文件。前 70% 有点击请求的起始时间确定训练分界，分界前已结束的请求用于统计笔记之间的转移。给每个历史锚点选取关联笔记，把共现次数除以目标笔记出现过的训练请求数的平方根，按阅读顺序加权，余下的位置由训练期热门笔记补满。较晚 15% 的请求逐条回放，服务器历史只吸收在当前请求之前已经结束的请求。代码里可以直接看到如何训练、怎样过滤已读笔记以及分母如何计算。 [基线代码](../src/backend/offline/benchmark_reading_history.py) · [Qilin 数据集](https://huggingface.co/datasets/THUIR/Qilin)

在仓库根目录运行，以下依赖版本与这次 CPU 复跑一致。Python 3.10 或 3.11 均支持这两个依赖。

```bash
python3 -m venv .venv-replay
. .venv-replay/bin/activate
python -m pip install numpy==2.2.6 duckdb==1.4.4
mkdir -p datasets/recommendation_train
curl --fail --location --retry 3 \
  'https://huggingface.co/datasets/THUIR/Qilin/resolve/2d79000cef450b99f6423357ce86e5c132d32dd5/recommendation_train/train-00000-of-00001.parquet' \
  --output datasets/recommendation_train/train-00000-of-00001.parquet
PYTHONPATH=src python -m backend.offline.benchmark_reading_history \
  'datasets/recommendation_train/*.parquet' --output reading-history.json
PYTHONPATH=src python -m unittest backend.offline.test_reading_history_ranking
```

输入文件的 SHA-256 为 `42b3679342c369c5df3802355a5fd0029dcedc5709a2248497ae1ac6fe56533d`。CPU 版本的候选来自训练期获得过点击的 127,476 篇笔记，使用相同的 12,516 条测试请求。直接使用最近阅读，Recall@100 从 **0.5251% 到 0.5672%**，命中从 264 到 301；保留原前九十的方案命中 271 次。服务器从头跑了两遍，输出文件逐字节一致。全库版本还使用向量索引、兴趣模型和排序权重，需要相应的模型产物。 [CPU 完整结果](experiments/portable-final.json)

## 复跑搜索和推荐的字符 BM25

公开候选上的 BM25 复测读取 Qilin 测试 Parquet 和官方相关性标注。将 `notes`、`search_test`、`recommendation_test` 放在 `datasets/`，然后运行下面的命令。推荐使用发布数据里的历史标题查询。服务器上搜索 MRR@10 为 0.51094，推荐为 0.55581。NumPy 版本影响同分候选的排序，复测环境使用 NumPy 2.2.6。

```bash
python -m pip install rank-bm25==0.2.2
git clone https://github.com/RED-Search/Qilin.git qilin-reference
git -C qilin-reference checkout 299c02667e1dc98dd8e62aa5e13a8e04a9d0363b
PYTHONPATH=src python -m backend.offline.evaluate_qilin_bm25 \
  --data-dir datasets --qrels-dir qilin-reference/datasets --output bm25.json
```

## 连续翻页

训练索引里的笔记转移和热门表在一次服务启动期间固定。推荐接口按有序阅读历史缓存这一步的候选，最多保留 64 份。每次请求仍会读取用户目前的历史，随后计算实时趋势、请求排除项和模型排序。

在 256 位用户上，缓存与原计算的 518,058 个候选逐项对齐了笔记、分数和原因。重复读取时，这一个步骤的中位耗时从 **0.180 毫秒**降到 **0.0045 毫秒**，读取转移表的 SQL 次数降到零。另用同一份数据库启动两个新服务，在 64 位用户的 256 对推荐页面、18 对冷启动页面和 12 对搜索页面上核对了结果。第二页服务端中位耗时从 6.77 毫秒降至 6.17 毫秒，p95 从 14.47 毫秒降至 10.95 毫秒。 [组件测量](experiments/training-feed-cache.json) · [接口对照](experiments/feed-pages.json)

```bash
PYTHONPATH=src python -m backend.offline.benchmark_training_feed_cache outputs/text-baseline.sqlite3
```
