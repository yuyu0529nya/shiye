# 推荐前两名的按需复核

[实验记录](../../docs/experiments/adaptive-ranking) · [全候选排序](../qilin_ranking) · [线上 A/B](../../docs/experiments/qwen4-attention-ab.md)

这里把轻量模型对前两名的分歧，转成一次可选的 Qwen4 调用。模块没有网络、文件写入或 GPU 初始化逻辑，也不会修改线上分组。

## 从两个分数接近的候选开始

在仓库根目录运行。下面的分数和回调是人为构造的单元示例，用于说明输入和输出。

```python
from tools.qilin_routing.router import Candidate, rerank

# 笔记编号、序列分数、近期兴趣修正、点击树修正、成对排序树修正
page = [Candidate(5, 0, .03, 0, 0), Candidate(9, .01, 0, .04, .04)]
result = rerank(page, history=[3, 7], page_size=12, review=lambda a, b, h: 17)
print(result)  # Decision(ranking=(9, 5), called=True, reason='swap')
```

- [router.py](router.py) 以 BERT 原始顺序读取前十，去掉填充项。传入整页候选数和由近到远的历史。近期兴趣修正和两棵树的修正分别截断到 ±0.45。原模型把近期兴趣加到序列分数上。新提议再加两棵树的平均修正，总修正截断到 ±0.55。
- 两套排序必须恰好颠倒同一对前两名，分差都不超过 0.06，整页最多 20 条。只从最近四条历史中剔除本页前十的笔记。历史为空时跳过调用。可选的 `guard=True` 还要求序列模型支持挑战者。
- 回调收到挑战者、原第一名和筛选后的历史。返回支持挑战者的票数，满票 32，至少 17 票才交换。回调明确返回 `None` 时沿用原排序。上游适配器负责处理超时。其他异常会向调用者抛出。实验将两个展示次序一起编码，32 个线性读出头共享表示，只做一次批量前向计算。
- [interest.py](interest.py) 包含候选与历史的 124 维特征以及两棵 LightGBM 残差树的训练函数。调用 `matrix` 需要同一向量空间的文本和封面矩阵、封面可用标记、按笔记 ID 排列的 14 列以上属性表。向量和标记末尾有一个填充行，属性表不含该行。输入为两张整数矩阵，分别是每页候选和最近 20 条历史。输出形状为批大小 × 候选数 × 124。
- 树模型训练使用 NumPy 和 LightGBM。只把时间切分后的训练行交给 `train_residuals`，原始分数、二值标签和布尔有效掩码与候选矩阵同形。推理使用 `raw_score=True`，按 binary、lambdarank 顺序填入 Candidate 最后两项。时间切分参考 [split.py](../qilin_ranking/split.py)。

## 核验范围

```bash
python3 -m unittest discover -s tools/qilin_routing
python3 tools/qilin_routing/verify.py
```

基础检查使用标准库。安装 NumPy 后还会检查特征顺序、填充和历史去重。测试覆盖平票、候选保护、空历史、无返回值和异常输入。核验脚本复算分段加权均值、配对差值、首位命中、固定预算召回与计算耗时节省率。P95 和置信区间只核对已有记录。

整理时，两个路由策略在 22,007 条缓存记录上的触发选择、输入次序和最终排名都与原实现一致。另在四组中按步长 29 抽取 761 条记录，124 维特征与原实现逐项一致。这包含存档和重复评测窗口，不用于报分。公开包不含读出头权重、请求级数据、向量缓存及大模型服务，因此从原始 Parquet 到全部结果的重训仍需自行准备这些输入。
