# 验收复核

[技术报告](../../docs/experiments/acceptance) · [逐方案 CSV](../../docs/experiments/acceptance/scorecard.csv)

## 核对公开汇总

在仓库根目录执行，只需 Python 3.10 及以上标准库。

```bash
python3 tools/acceptance/verify.py
python3 tools/qilin_ranking/verify.py
python3 tools/qilin_routing/verify.py
python3 tools/sequence_ab/verify.py
```

第一条从项目档案重建指标表，检查外部基线均值、胜负计数、分时段加权、消融基线与上游档案、模型体积和延迟分位数。只有主动加 `--write` 才会覆盖 CSV。表中分数为 0 至 1 的小数，空白表示该口径没有汇总该项。只在相同 protocol 内比较。归档路径相对于 `docs/experiments`。同一方法可能作为后一轮的基线再次列出。345 行不代表 345 次独立试验。

## 从服务器冻结快照复算

需另备有权使用的 Qilin 数据、受信任的运行快照和依赖。仓库没有用户日志、逐请求预测、模型权重和动态库。以下步骤复算指标和测时，不重新训练模型。准备六个绝对路径并导出为环境变量。

| 变量 | 内容 |
| --- | --- |
| REPLAY | [序列回放](../sequence_ab)运行目录及 env.sh、原始数据路径和解释器 |
| SOURCE | [联合兴趣](../joint_interest)训练输出和脚本 |
| ADAPT | [自适应候选](../adaptive_pool)预测、特征、模型和 diverse.so |
| HARD | [困难负样本](../hard_rank)冻结预测、模型、特征及 code 目录 |
| KD | [时间蒸馏](../qilin_ranking)评测的 per-test-direct.npz |
| LONGSEQ | 同批基线的 hist-test.npz 和 per-test-direct.npz |

```bash
runner="$PWD/tools/acceptance/run.sh"
work=$(mktemp -d)
(cd "$work" && bash "$runner")
ls "$work"
```

- `external.py` 核对共同模型的逐请求成绩，用同序的用户 ID 复算对照与区间，写出 external.json。
- `ablation.py` 读取冻结预测与原始点击，八种融合开关均保留 63 次冷启动兜底。E 的权重为 0.25，C 和 R 的权重分别为 0.60 × 0.45、0.60 × 0.55。对照组与完整方案逐项匹配原存档的前百 ID。另测关闭试放及关闭两项后处理。产出 ablation.json。
- `bench.py` 在同一 CPU 上逐请求重算模型输出，固定单线程，每条请求随机轮换三个版本，验证前百与冻结分数一致。计时范围见 bench.json。另建空目录重复执行可得到第二轮记录，耗时受机器负载影响。
- 两个配对分析均复用序列回放环境的 metrics.paired，种子 6321，按用户重采样 4,000 次。分数差区间使用第 2.5 和 97.5 百分位，保留同一用户的全部请求。

## 补充历史实验

`stages.py` 单独提取早期对照，仅写入聚合分数和计数。设置 BENCHMARK、JOINT_RANK、E2E、COGEN、JOINT_FLOW 五个环境变量，依次指向服务器归档的同种子外部基准、全候选联合排序、首轮端到端、生成式检索和召回排序联合训练目录。在空目录运行该脚本生成 stages.json。前两项读取 scores.csv，后面依次读取 results.json、包含 bridge.json 的生成式运行记录及 summary.csv。核对早期排序对照、原序列 LambdaRank 和复用的 300 位通道计数。

| 指标表前缀 | 对照范围 |
| --- | --- |
| search_rank / search_catalog | 给定搜索曝光候选 / 全库检索 |
| rec_initial / rec_joint_rank / rec_rank | 初轮多任务、全候选联合排序、后续蒸馏。带后缀的 rec_rank 行按时段和融合方式分开 |
| rec_catalog / rec_window | 官方请求全库召回 / 晚间分时段实验 |
| rec_retrieval300 | 有历史请求的单独 300 位通道，Recall@300 只计算这一通道 |
| rec_original / rec_cogen / rec_joint_flow | 晚间端到端初轮、生成式检索、召回与排序联合训练 |
| rec_bert_top10 / rec_routing | BERT 前十固定重排 / 按需调用实验 |
| rec_sequence / rec_replay | 6,167 次序列策略回放 / 10,942 次自适应候选和新排序回放 |
