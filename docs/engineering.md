# 工程指南

拾页提供两种运行方式。文本版从公开的 Qilin Parquet 构建一个 SQLite 索引，即可在浏览器里体验 BM25 搜索和基于阅读转移的推荐。模型版加载离线生成的向量索引和排序权重。两者共用 FastAPI 和 Vue 前端。[返回项目首页](../README.md)

## 运行文本检索网页

准备 Python 3.10、uv、Node.js 22.16 和 npm。在仓库根目录执行下列步骤。

1. 从 Qilin 下载 `notes`、`user_feat`、`search_train` 和 `recommendation_train`，保留每个目录中的 Parquet 文件。网页只用文本时可以跳过图片包。[Qilin 数据文件](https://huggingface.co/datasets/THUIR/Qilin/tree/main)
2. 将四个目录放在 `datasets/` 下，安装依赖并构建前端。

   ```bash
   uv sync
   (cd src/frontend && npm ci && npm run build)
   ```

3. 构建索引。输出文件名应是新文件，已有索引可直接用于下一步。

   ```bash
   PYTHONPATH=src uv run python -m backend.online.build_baseline_index \
     --data-dir datasets --output outputs/text-baseline.sqlite3
   ```

4. 启动服务，在浏览器打开 `http://127.0.0.1:18080/login`，选一位用户即可进入发现页。

   ```bash
   PYTHONPATH=src uv run python -m backend.online.api.main \
     --host 127.0.0.1 --port 18080 --baseline-index outputs/text-baseline.sqlite3
   ```

如果要显示封面，从作者提供的百度网盘下载图片包（提取码 `cyh6`），解压在 `image/` 并保留原始相对路径。复跑公开候选排序还需要 `search_test`、`recommendation_test` 和官方点击标注。[百度网盘图片包](https://pan.baidu.com/s/1OC098qc2seV_FQlEo5ZBlg?pwd=cyh6) · [数据与标注下载](../README.md#数据集与下载) · [BM25 复测步骤](reading-history.md#复跑搜索和推荐的字符-bm25)

### 前端开发

在 `src/frontend/` 运行 `npm run dev` 启动 Vite，`npm run typecheck` 检查类型，`npm run storybook` 单独查看组件。网页从 `/login` 选择用户，`/` 提供发现页和搜索，`/detail` 展示笔记及排序名次，`/user` 展示近期行为。[前端源码](../src/frontend/src) · [页面路由](../src/frontend/src/router/routes.ts)

### 推荐 A/B 测试

在文本版服务上启用。浏览器首次进入推荐首页后固定分到 A 或 B，目标比例为 50/50。A 组沿用现有顺序，B 组用两轮中文 BERT 重排首屏候选的前十条。条件不足或打分服务不可用时，B 组会返回原顺序，并记录实际使用的排序。

先准备文本索引、构建前端，再准备两轮 BERT 权重和对应编码器。打分进程使用支持 BF16 的 CUDA GPU。[BERT 训练命令](experiments/qilin-baseline-comparison.md#复跑两轮中文-bert)

```bash
PYTHONPATH=src uv run --with transformers==4.57.6 python -m backend.online.serve_rec_bert \
  --encoder models/bert-base-chinese \
  --checkpoint outputs/qilin-rec-bert/continued/bert-cross.pt --port 19884
```

在另一个终端启动网页。密钥需要与已有事件库一起保留，首次创建即可。

```bash
mkdir -p outputs/recommendation-ab
if [ ! -s outputs/recommendation-ab/secret ]; then
  (umask 077; uv run python -c 'from secrets import token_bytes; open("outputs/recommendation-ab/secret", "xb").write(token_bytes(32))')
fi
PYTHONPATH=src QILIN_AB_DIR=outputs/recommendation-ab QILIN_AB_SCORER_PORT=19884 \
  uv run python -m backend.online.api.main \
  --host 127.0.0.1 --port 18080 --baseline-index outputs/text-baseline.sqlite3
```

推荐卡片有至少一半进入视窗时记曝光。每次推荐中的同一篇笔记只记一次曝光和点击，先收到点击时同时补记曝光。汇总按原分组计算点击率，并列出回退到原排序的曝光量。

```bash
PYTHONPATH=src uv run python -m backend.online.recommendation_experiment \
  outputs/recommendation-ab/events.sqlite3
```

## 训练与部署

DSSM 与 DIEN 流程分为样本构建、特征生成、模型训练、部署和 Redis 特征写入五步。`search` 和 `rec` 分别训练，可用 `--only` 选择阶段，或用 `--train` 选择训练子任务。[离线调度代码](../src/backend/offline/pipeline.py)

```bash
uv run python src/backend/offline/pipeline.py --scene search
uv run python src/backend/offline/pipeline.py --scene rec
```

| 阶段 | 实现 |
| --- | --- |
| 构建候选 | [DSSM 双塔](../src/recall/dssm_trainer.py) 生成向量供 Faiss 检索。[Swing](../src/recall/build_swing_index.py)、[UserCF](../src/recall/build_usercf_index.py) 和[序列转移](../src/recall/build_seq_transition_index.py)补充候选。 |
| 决定顺序 | [GBDT 粗排](../src/training/gbdt_ranker.py)缩小候选集，[DIEN 精排](../src/training/dien_ranker.py)结合用户行为序列打分，服务端完成去重与重排。 |
| 服务请求 | [在线流程](../src/backend/online/pipeline.py)编排召回和排序，[FastAPI](../src/backend/online/api/main.py)为网页提供结果、详情和行为接口。 |

```bash
# 生成搜索样本与特征
uv run python src/backend/offline/pipeline.py --scene search --only data,feature

# 训练推荐召回与粗排
uv run python src/backend/offline/pipeline.py --scene rec --train recall,preranking
```

部署后的模型、索引和 `active_bundle.json` 位于 `outputs/deploy/{scene}/{tag}/`。备好产物后，在仓库根目录运行 `./start.sh`，浏览器访问 `http://127.0.0.1:18080/login`。日志位于 `.qilin/log/`，用 `./stop.sh` 停止服务。实时用户特征使用 Redis，启动脚本可复用已有实例或启动 Docker 容器。[启动脚本](../start.sh)

### 数据与实验产物

| 目录 | 内容 |
| --- | --- |
| `datasets/`、`image/` | 公开笔记、用户特征、交互日志和笔记图片 |
| `features/`、`embeddings/` | 请求与笔记特征、笔记图文向量和查询向量 |
| `outputs/data/`、`outputs/index/`、`outputs/models/` | 训练样本、召回索引和训练权重 |
| `outputs/deploy/`、`outputs/serving_cache/` | 服务加载的模型包和指标快照 |

全库推荐实验使用的向量索引、排序权重和推理端点需单独准备。文本服务可用 `--ranking-config` 接入这些资源。仓库附有可直接复算的聚合计数，以及能从公开原始日志重训的 CPU 基线。[推荐实验与输入说明](reading-history.md)

### 缓存与指标

Redis 按用户记录画像、近期行为、历史笔记和曝光去重信息。用户操作经 API 写入后，会使对应的服务缓存失效。文本推荐另有一层按阅读历史索引的内存缓存，只保存训练期统计得到的候选，每次请求仍单独处理排除项、趋势和排序。[实时缓存](../src/backend/online/realtime_cache.py) · [文本推荐翻页对照](reading-history.md#连续翻页)

原 DSSM、DIEN 部署的分阶段指标和延迟保存在快照中。该版本已观察过官方测试集，特征的时间隔离也未完成核验。当前按时间留出的推荐实验有单独的协议和记录。[旧部署快照](../src/backend/online/full_test_metrics.json) · [推荐实验](reading-history.md#全库回放)
