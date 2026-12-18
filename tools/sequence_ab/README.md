# 原序列召回与联合排序

[效果与取舍](../../docs/experiments/sequence-ab) · [服务入口](../../src/backend/online/sequence_experiment.py) · [部署与统计](../../docs/engineering.md#推荐-ab-测试)

## 复核公开结果

在仓库根目录运行。第一条只需 Python 标准库，第二条需要安装项目依赖。

```bash
python3 tools/sequence_ab/verify.py
PYTHONPATH=src python3 tools/sequence_ab/test_sequence.py
```

第一条检查 42 行汇总数据、前百召回率、命中数、配对区间、部分源码的 SHA-256 和两张 README 图。第二条用合成数据检查名单一致性、同类降权、曝光隔离、翻页、回退和旧版延迟点击。验证聚合结果不需要用户数据。用原始日志独立重算需准备 Qilin 和冻结快照。

## 设计

| 阶段 | 输入与产物 | 关键实现 |
| :--- | :--- | :--- |
| 用户档案 | 从 SQLite 只读事务取近期交互和阅读记录，最多 20 篇 | [profiles.py](profiles.py) |
| 召回与筛选 | 2,700 个保留位置 + 300 个序列位置，先取 210 篇，再选出两组共同的前百 | [retrieve.sh](retrieve.sh) · [candidates.sh](candidates.sh) |
| 排序 | 用户兴趣与候选匹配，联合预测入池、曝光及曝光后的点击 | [训练损失](reference/learn.py) · [图文特征](reference/embed.py) · [推理](reference/serve.py) |
| 导出 | 对同一份前百分别计算 LambdaRank 和新排序。保存原始召回位置与主题，拒绝越界或不一致的名单 | [features.py](features.py) · [export.py](export.py) |
| 请求时 | 签名分流，B 组在前百内调整前十，后续页保留相对顺序 | [分流](../../src/backend/online/recommendation_experiment.py) · [去重](../../src/backend/online/sequence_experiment.py) |
| 评估 | 从全部点击出发，按用户做配对抽样，另用集合运算复核 | [评测](reference/metrics.py) · [独立复算](reference/crosscheck.py) · [逐行比对](verify_replay.py) |

**为什么保留原召回？** 在 19–22 点的 12,313 次请求里，原序列召回加新版排序命中 1,176 次。连召回也换掉后，前百召回率从 11.1639% 升至 11.1750%，前十反而少命中 6 次。线上让两组共用原召回，有利于判断同一批笔记换个排法的实际影响。

**怎么打分？** 三个随机种子训练同一网络，使用历史反馈、文本与封面特征。每个网络把曝光分数、条件点击的对数概率、入池分数和兴趣相似度合并。对三个网络取平均，再用历史开发集上的 [LightGBM 校准模型](reference/calibrate.py) 校准。最终分数取 75% 校准输出和 25% 网络均分。此处的分数只用于排序。

**怎么减少重复？** 固定前两名。第 3 至 10 名每次从剩余候选选择调整后分数最高的笔记，平分时保持原顺序。

- 全局曝光过 `n > 0` 次，减去 `0.05 × (0.65 + 0.35 × ln(1 + n))`。
- 同一读者此前见过，额外减去 `0.325`。
- 当前列表已选的大类和细类次数为 `a`、`b`，减去 `0.08 × (0.45 × min(a, 3) + 0.90 × min(b, 2))`。

[离线回放](reference/diverse.cpp)按历史用户和模拟列表计数，时间戳相同的请求互不影响。线上按浏览器和真实曝光计数，最近 24 小时内只有 B 实际提供的曝光参与计算。两者用了相同的选取规则，曝光环境不同。线上只对有历史的档案使用这套策略。请求到达时不会重新检索全库。

## 生成服务文件

`reference/` 归档关键模型和评测源码。完整构建依赖已有的冻结实验包，包含上游检索代码、索引、封面和文本向量、交互快照、三个网络权重、校准树和 LambdaRank。仓库不分发用户名单、点击明细、密钥和模型快照。单独克隆仓库可以核验公开汇总，无法直接重建线上数据。

在存有上述资产的主机上，将 `REPLAY` 指向已核验的完整回放目录，将 `INDEX` 指向线上索引。两者均使用绝对路径。回放目录中的 `env.sh` 负责加载上游模块、模型目录和受限的 GPU 启动函数。此批次使用 1、4 号卡。先检查剩余显存和利用率，再按 GPU UUID 隔离进程。

```bash
bash tools/sequence_ab/build.sh outputs/sequence
python3 tools/sequence_ab/report.py outputs/recommendation-ab/events.sqlite3
```

构建目录须为新目录。生成的 `release.npz` 含 `version`、一维 `users` 和形状为用户数 × 100 的 `old`、`new`、`utility`、`topic`、`subtopic`、`positions`。后四个矩阵逐列对齐 `new`。两套名单均为笔记编号，位置从 1 开始。档案使用索引中的历史，特征时间锚定在历史特征库末端。本次构建分阶段运行，`build.sh` 为同一流程的串行入口。

## 发布验收

1. 在独立端口和独立 SQLite 副本启动待发布版本。测试事件目录使用一次性密钥，创建标记文件 `isolated-test`。用 `check_http.py PORT RELEASE COLD_UID --qa QA_DIR` 验收翻页、归因、暂停和恢复。不要将测试连接指向正式库。
2. 在前端安装依赖后，从 `src/frontend` 运行 `SHIYE_DISPOSABLE_QA=1 node ../../tools/sequence_ab/qa_browser.cjs`。本地端口 18958 必须只通向隔离服务。测试使用独立 Chrome 上下文登录体验档案，检查可见曝光和详情点击。
3. [switch.sh](switch.sh) 供已有 systemd 运行时服务使用。它核对当前 PID、验收文件摘要和专属配置后切换，健康检查或分组验证失败时撤销该配置。主机专用启动文件和配置保留在部署目录。正式验收使用不带 `--qa` 的 HTTP 检查，仅发 GET。
4. 回退 B 组可使用暂停标记。整版回滚在部署目录执行 `bash switch.sh rollback`，仅撤销本次写入且内容仍一致的覆盖文件。该主机原有服务是临时单元，重启后需要恢复服务配置。
