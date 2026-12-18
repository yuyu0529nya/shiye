# 实时推荐体验版

[实验设计、指标、消融和限制](../../docs/experiments/realtime/README.md) · [实时检索](../../src/backend/online/realtime.py) · [网页接入](../../src/backend/online/realtime_feed.py)

## 部署范围

独立预览实例使用已有的文本版 FastAPI 启动命令，设置 `QILIN_REALTIME_DIR` 指向构建资产，`QILIN_AB_SEQUENCE` 指向匹配版本的 release.npz，`QILIN_AB_DIR` 指向独立事件目录。使用单独的行为索引、密钥和事件库。不要复用正式 A/B 的数据库。仅启用体验模式时按需导入 faiss-cpu 和 LightGBM。建议设 OMP_NUM_THREADS、OPENBLAS_NUM_THREADS 和 MKL_NUM_THREADS 为 1。启动前为独立索引创建 `CREATE INDEX IF NOT EXISTS realtime_behavior_ts ON behaviors(ts DESC)`。

刷新使用新的 refresh_key。每个会话的后续页沿用同一顺序，最多缓存 4,096 组，30 分钟过期。暂停标记为事件目录内的 pause-realtime。推荐页状态 updated 表示刷新时使用了近期反馈，no_recent_feedback 表示沿用原图文排序，no_history 表示无快照用户，fallback 表示异常后回退。当前计入兴趣的反馈为搜索与推荐中的点击、点赞和收藏。实时兴趣由 SQLite 的当前行为状态计算，最多读最近三十分钟的五万条正反馈，当前版本不依赖外部缓存。以毫秒记录在线事件，离线按秒回放。

## 复跑

在独立的空工作目录运行，脚本目录为仓库的 tools/realtime。依赖与上轮一致的冻结快照，尤其是 SITE 线上档案目录、SNAPSHOT 特征库、JOINT 图文向量与训练产物、REPLAY 原序列名单及 PUBLIC 公开测试 Parquet。配置 PYTHONPATH 使其包含仓库 src、上游 metrics 和 policy 模块，当前目录需有 reference/diverse.cpp 编译得到的 diverse.so。上游模块和数据说明见 [sequence_ab](../sequence_ab)。本仓库未分发真实档案、索引、模型权重或私有事件。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir assets
python "$SCRIPTS/build.py"
python "$SCRIPTS/replay.py" dev
python "$SCRIPTS/evaluate.py" tune
python "$SCRIPTS/replay.py" test
python "$SCRIPTS/evaluate.py" test
python "$SCRIPTS/guard.py" test
python "$SCRIPTS/replay.py" frozen
python "$SCRIPTS/guard.py" frozen
python "$SCRIPTS/isolate.py" test
python "$SCRIPTS/isolate.py" frozen
python "$SCRIPTS/audit.py"
```

qa.py 只适用于本机 18966 的一次性实例，工作目录下须有测试行为库 qa/index.sqlite3、独立事件目录 qa/events 和标记 qa/disposable。browser.cjs 在前端依赖目录运行，要求 SHIYE_DISPOSABLE_QA=1 且本机 18958 仅转发到上述测试实例。两个脚本都会写入测试交互，不要对正式服务执行。
