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

发现页通过 `/api/feed?scene=rec&ab=1` 参与分流。签名 Cookie 标识浏览器，按实验编号和浏览器做 HMAC 哈希，50/50 固定分组。同一浏览器切换档案仍在同组。旧事件按原编号验签入库，不能与新实验合并。

| 实验 | A 组 | B 组 |
| :--- | :--- | :--- |
| **`rec-sequence-mild-v1` · 当前** | 原序列召回 + LambdaRank | 相同前百 + 联合排序 + 轻度去重 |
| `rec-qwen4-history-top10-v1` · 上一版 | BERT | 注意力 LoRA 与阅读历史融合 |
| `rec-qwen4-attention-top10-v1` | BERT | BERT 与注意力 LoRA 等权融合 |
| `rec-qwen4-top10-v1` | BERT | BERT 与 Qwen4 图文排序融合 |
| `rec-bert-top10-v1` | 网页原排序 | 中文 BERT 重排首屏前十 |

#### 原序列召回和新版排序

先准备文本索引、构建前端并生成[版本化排序文件](../tools/sequence_ab)。文件只含有历史的档案，每行包括相同 100 篇笔记的两套顺序、新排序分数、大类、细类和召回位置。模型和用户档案在构建时冻结，数据更新需要重新生成文件。线上无需启动模型打分服务。

```bash
export QILIN_AB_DIR="$PWD/outputs/recommendation-ab"
mkdir -p "$QILIN_AB_DIR"
if [ ! -e "$QILIN_AB_DIR/secret" ]; then
  (umask 077; python3 -c 'import os,secrets,pathlib; (pathlib.Path(os.environ["QILIN_AB_DIR"])/"secret").open("xb").write(secrets.token_bytes(32))')
fi
unset QILIN_AB_ATTENTION_PORT QILIN_AB_QWEN4_PORT QILIN_AB_HISTORY_DIR
export QILIN_AB_SEQUENCE="$PWD/outputs/sequence/release.npz"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src uv run python -m backend.online.api.main \
  --host 127.0.0.1 --port 18080 --baseline-index outputs/text-baseline.sqlite3
```

- **翻页**　先排除用户已刷过的笔记，再从剩余名单排序。按浏览器、用户、刷新标识、排除集合与页大小缓存 30 分钟，单进程保留最近 4,096 份。翻页复用同一顺序。名单用尽后不从前百之外补位。接口的 `scores.final` 为最终名次的倒数。
- **曝光**　仅给第一页前十签发一小时有效的事件凭证。页面处于前台且卡片可见面积至少 50% 时上报，点击可补记曝光。同一实验、浏览器、请求、笔记只计一次。B 的曝光统计仅使用该实验最近 24 小时实际由 B 提供的曝光。
- **回退**　无历史的档案记为 `baseline/no_history`。B 读取曝光失败记为 `control/sequence_fallback`。创建 `$QILIN_AB_DIR/pause-sequence` 可立即让 B 使用 A 的顺序，状态为 `sequence_paused`。移除该标记后恢复。文件缺失、版本不符、前百集合不同或分数异常会阻止启动，部署时保留上一版服务与配置供整版回滚。
- **统计**　执行 `python3 tools/sequence_ab/report.py "$QILIN_AB_DIR/events.sqlite3"`。主表按原分组统计浏览器、曝光、点击和 CTR，明细按实际策略与回退原因拆分。零曝光时 CTR 为空。浏览器之间共享 B 的全局曝光计数，解读差异时需考虑该依赖。

[本次离线指标与线上验收](experiments/sequence-ab) · [上一轮注意力 LoRA 评测](experiments/qwen4-attention-ab.md)

#### 历史实验 · BERT 服务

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

推荐卡片有至少一半进入视窗时记曝光。每次推荐中的同一篇笔记只记一次曝光和点击，先收到点击时同时补记曝光。汇总按原分组计算点击率，并列出按回退排序展示的曝光量。

```bash
PYTHONPATH=src uv run python -m backend.online.recommendation_experiment \
  outputs/recommendation-ab/events.sqlite3
```

#### 注意力 LoRA 重排

准备原生 worker、Qwen4 Q8_0 GGUF 底座和注意力 LoRA GGUF。原生 worker 的构建与 LoRA 训练见[复跑入口](experiments/qwen4-attention-ab.md#复跑入口)。打分服务监听本机地址。权重的 SHA-256 来自该次评测报告，启动时会核对。

```bash
PYTHONPATH=src uv run python -m backend.online.serve_qwen4_attention \
  --executable "$ATTENTION_WORKER" --model "$QWEN4_MODEL" \
  --adapter "$ATTENTION_ADAPTER" --adapter-sha256 "$ATTENTION_SHA256" --port 19920
```

保留已有的 `QILIN_AB_DIR`、该目录下的密钥和 `QILIN_AB_SCORER_PORT`。启动网页时设置 `QILIN_AB_ATTENTION_PORT=19920`，即可启用 `rec-qwen4-attention-top10-v1`。打分默认等待 1.25 秒，可通过 `QILIN_AB_ATTENTION_TIMEOUT` 配置。服务过载、超时或不可用时，B 组返回 BERT 顺序。事件中的 `assigned` 保留 B 组身份，`served` 记实际排序，`status` 记回退原因。

```bash
PYTHONPATH=src uv run python -m backend.online.recommendation_experiment \
  outputs/recommendation-ab/events.sqlite3 --experiment rec-qwen4-attention-top10-v1
```

切回图文版时，在网页启动环境中移除 `QILIN_AB_ATTENTION_PORT`，按下一节设置图文服务。旧页面签发的事件仍用同一密钥验签，并按各自的实验 ID 入库。部署验收用独立事件库记录测试流量。

#### Qwen4 图文重排

准备一个支持图文输入的 Qwen4-35B-A3B OpenAI 兼容服务，并将模型别名设为 `qwen4-rec`。图文实验和注意力 LoRA 实验分别启用。在启动网页时设置 `QILIN_AB_QWEN4_PORT` 为服务的本机端口，即可启用 `rec-qwen4-top10-v1`。A 组使用现有 BERT 排序，B 组把同样十篇笔记的文字和封面交给 Qwen4，再把两套名次融合。默认 Qwen4 权重为 0.6，最多等 3 秒，分别可通过 `QILIN_AB_QWEN4_WEIGHT` 和 `QILIN_AB_QWEN4_TIMEOUT` 配置。只在新实验开始时调整这些值。

缺少可读封面或 Qwen4 返回超时、无效名次时，B 组沿用 BERT 顺序，正式统计仍按原分组计入。旧实验事件和新实验事件用不同实验 ID 存在同一个库中。切换时保留原密钥，老页面已经签发的曝光和点击仍可入库。

```bash
PYTHONPATH=src uv run python -m backend.online.recommendation_experiment \
  outputs/recommendation-ab/events.sqlite3 --experiment rec-qwen4-top10-v1
```

离线回放用完整公开推荐测试集和冻结的 BERT 候选分数，固定每次请求的候选集合。分别用 `--mode text` 和 `--mode image` 跑两遍，报告 BERT、Qwen4 和融合排序的 MRR@10、命中、有效打分比例与延迟。每条请求的结果随运行写入 SQLite，复跑时可续接。需要公开数据的原始推荐测试 Parquet、正文数据、点击标注与封面索引。

```bash
PYTHONPATH=src uv run python -m backend.offline.evaluate_qilin_rec_qwen4 \
  --data-dir datasets --qrels-dir qrels --bert-scores outputs/bert/official-scores.csv \
  --image-dir image --media-index outputs/note-media.sqlite3 \
  --ports 19910 --model-revision Qwen4-35B-A3B-Q8_0 \
  --mode image --output outputs/qwen4-image.sqlite3
```

两遍跑完后，运行 `backend.offline.compare_qilin_rec_qwen4`，用同一批请求比较有无图片时的重排，逐条统计 MRR 提升与下降，并按用户重采样计算区间。模型返回重复、遗漏或无效编号时，回放和线上一致，沿用 BERT 顺序并记录原因。使用 `--retry-failed` 仅重跑遇到服务错误的请求。

权重下载期间可以先运行图片准备。沿用上面的数据和封面参数，去掉 `--ports`、`--model-revision` 和 `--output`，加入 `--prepare-images outputs/qwen4-covers.sqlite3`。正式回放增设 `--image-cache outputs/qwen4-covers.sqlite3` 时会核对输入和缓存的指纹。使用缓存时，回放延迟不含预先完成的拼图时间。

融合权重可以先在独立开发集上选择。拾页使用两轮 BERT 训练结束后、公开测试开始前的 308 条推荐请求。图文回放完成后，`backend.offline.calibrate_qilin_rec_qwen4` 会检查时间范围及数据指纹，以开发集 MRR@10 从 0.2、0.4、0.6、0.8 和 1.0 中选权重。报告同时给出权重为零的 BERT 对照。冻结的同一权重用于公开测试的纯文字和图文两组，也用于线上 A/B。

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
