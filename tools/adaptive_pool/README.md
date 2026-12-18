# 实时召回的自适应名额分配

[指标和实验边界](../../docs/experiments/adaptive-pool) · [前置回放](../joint_interest)

## 运行

需要与上一轮一致的服务器归档。REPLAY 指向原序列回放，SOURCE 指向联合兴趣实验目录，需包含历史样本、图文特征、冻结权重、scripts、两段预测和 late 子目录。数据、逐条预测和权重留在服务器。复跑时需使用归档自带的 Python、GPU 保护函数和依赖。只请求 1 号卡，显存或负载检查未通过时退出。全程不操作线上服务。

```bash
runner="$(pwd)/tools/adaptive_pool/run.sh"
export REPLAY SOURCE
work="$(mktemp -d)"
cd "$work"
bash "$runner"
```

- setup.sh 重建独立请求的输入。pool_inputs.py 要求实时版保持完全相同的 3,000 个检索位置，原 210 篇中不再属于新检索结果的笔记被屏蔽。234 列是原名单和 24 条提议的比较表，包含已被屏蔽的位置，未向精排追加名额。
- heads.py 先计算检索分、时序和图文特征。admission.py 用点击加 0.35 倍曝光训练 LightGBM，选择新候选相对旧候选的分差门槛。开发集门槛 0.3，净命中优先，同分优先曝光覆盖。按得分取 210 篇后才运行排序头。额外筛选有计算开销，未测在线延迟。
- scoring.py 拟合按请求加权的点击模型与以历史打分为初值的残差模型。lock_policy.py 从 9 套融合参数中选 Hit@10 最高者，要求 NDCG@10 至少保留只换分配策略时的 98%。两模型最终各占一半。保留原来的第十位试放门槛。固定配额和自适应名单均执行相同的两套排序，分别做消融。
- pages.py 在读标签前保存预测，逐条核对原版和固定版。verify.py 以用户为单位执行配对重采样。routing.py 和 route_eval.py 为看过主评测结果后追加的分组试验。trace_hits.py 独立从 Parquet 按集合复核。主结果与探索结果分开保存。results.json 中 users_hit_requests 表示命中请求数，hits10 表示命中点击数。
- 原始 locked.json 存在实验目录中。仓库副本用环境变量替代服务器绝对路径，manifest.json 和 route-lock.json 记录的是服务器原始文件摘要。
