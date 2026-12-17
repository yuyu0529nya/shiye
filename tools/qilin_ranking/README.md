# 推荐排序 · 时间隔离蒸馏

[实验结果与方法](../../docs/experiments/ranking-20261217)　/　[返回拾页](../../README.md)

## 不需要 GPU 的核验

在仓库根目录执行以下命令，只使用 Python 标准库。

```bash
python3 tools/qilin_ranking/verify.py
```

脚本读取公开的聚合记录，核对成绩差、相对提升、配对胜负、长短列表加权均值和四段时间边界。无法从这些汇总表恢复单条请求或重新抽样置信区间。

## 从特征缓存开始训练

这里保留了主实验的时间切分、神经排序器、树模型、负样本挖掘和学生损失。数据路径已改为相对当前工作目录的 `inputs/`。运行需要单张可用 CUDA 卡、NumPy、DuckDB、PyTorch 2.7 和 LightGBM 4.6。原实验使用 L40S。训练前请仅让进程看见分配给它的一张空闲卡。

本目录不包含原始数据、预计算向量、训练权重或完整的上游特征生成链路。下列输入必须使用相同的笔记编号、请求顺序和候选行顺序。代码针对本轮 Qilin 快照校验请求数和截止时间。仅下载原始数据无法直接运行训练命令。

| inputs 下的输入 | 约定 |
| :--- | :--- |
| recommendation_train/*.parquet | Qilin 原始训练文件，保留原始文件行号和时间 |
| {split}.npz | train、dev、test、gap、evening 各一份。sizes 为各请求候选数，hist 为最近 20 篇点击，qid、pid、label 按候选平铺。训练以外标签全零 |
| hist-train.npz、aux.npz | user 为请求级用户编号。aux 是训练候选级收藏、赞、评论、分享标记 |
| q.npy、image.npy、present.npy | 2,048 维语义向量、512 维封面向量与封面可用标记。最后一行为填充值，编号 1983938 |
| notes.npy | 按笔记编号索引，前 11 列是内容属性，不含填充行 |
| static-{split}.npz、text-{split}.npz、image-{split}.npz | x 分别为 30 维静态特征、10 维文本匹配、10 维封面匹配 |
| prior-{split}.npy、taste-{split}.npy、similarity-{split}.npy | 31 维历史统计、44 维已点击与跳过偏好、7 维近期标题兴趣匹配 |

在**新的实验目录**中放好 inputs，设置 CODE 为此代码目录的绝对路径。输出会写到当前目录。下列命令训练主实验及对照，最后产生各个种子的模型参数和逐候选分数。

```bash
set -eu
python3 "$CODE/split.py"
python3 "$CODE/trees.py" ctr rank
for seed in 8101 8102 8103; do
    python3 "$CODE/neural.py" "$seed"
done
python3 "$CODE/mine.py"
python3 "$CODE/check.py"
python3 "$CODE/students.py" fresh kd random mixed both_random both
```

`fresh` 保留全候选列表损失与二元点击损失，`kd` 加入时间隔离蒸馏，`both_random` 和 `both` 分别额外使用随机和困难配对。老师不读取新增的七维标题匹配特征。其他探索组合、线上服务与外部基线未打包在这套训练入口中。
