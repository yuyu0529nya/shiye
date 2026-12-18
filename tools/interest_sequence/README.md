# 用户兴趣顺序对照

[实验结论](../../docs/experiments/interest-sequence) · [候选分配](../adaptive_pool) · [上一轮曝光与点击模型](../hard_rank)

在归档服务器的新空目录启动。依赖原序列快照 REPLAY、联合兴趣实验 SOURCE、自适应分配实验 ADAPT 和困难负样本实验 HARD 的绝对路径及其冻结产物。仓库只存代码与汇总指标，不含原始日志、用户预测及权重。脚本使用归档的 GPU 保护函数，只在 1、4 号卡满足启动条件时运行，训练和推理期间检查剩余显存。不会启动或更改线上服务。

```bash
runner="$(pwd)/tools/interest_sequence/run.sh"
export REPLAY SOURCE ADAPT HARD
work="$(mktemp -d)"
cd "$work"
bash "$runner"
```

1. examples_seq.py 复用曝光清洗代码，逐条核对训练笔记、点击标签和各阶段候选，检查历史顺序。
2. sequence.py 共享图文、主题、协同向量和一层 Transformer。候选通过注意力聚合历史。两版分别启用与禁用位置向量及位置偏置。完整历史都早于目标请求，模型只编码已有历史。不同用户的笔记只给辅助匹配任务作对照，点击损失和列表损失只使用实际曝光。每个种子按验证集点击对数损失选训练轮次。
3. compare_seq.py 根据开发集选择融合配置，要求 NDCG@10 和 Recall@100 均保留基线的 98%，优先 Hit@10，再看 NDCG@10。新模型使用相同权重。sequence_replay.py 校验摘要并保存预测。除无位置对照，还在推理时随机打乱序列分支，固定其他输入不变。
4. measure_seq.py 从日志核算、按用户聚类重采样。isolate.py 以集合交集复核命中，另外评估保留旧评分时叠加两个新模型的差值。它属于追加诊断。frozen.json 在仓库中使用环境变量替代上游路径，manifest.json 记录服务器原始文件摘要。
