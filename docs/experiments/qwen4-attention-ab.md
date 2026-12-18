# Qwen4 注意力 LoRA 推荐重排

> 历史实验记录。文中的线上配置对应当时的版本，当前发现页采用[序列召回与轻度去重 A/B](sequence-ab)。

在 Qilin 公开推荐测试集上，中文 BERT 的 MRR@10 为 **0.61451**。用早期点击记录微调 Qwen4 注意力层后，单独排序为 **0.61777**，与 BERT 等权融合为 **0.62000**。融合版已接入拾页推荐首页 A/B。[机器可读报告](benchmarks/qwen4-attention.json) · [线上配置](../engineering.md#推荐-ab-测试)

## 对照设计

| 设置 | 本轮口径 |
| :--- | :--- |
| 训练 | 59,048 条较早的推荐请求，使用已点击和已曝光未点击的笔记作为监督 |
| 开发集 | 308 条在训练结束后、公开测试前发生的请求，用来选择训练轮次 |
| 正式测试 | 完整的 11,115 条公开推荐请求，标签来自官方点击标注 |
| 排序范围 | 各方法使用同一批冻结候选。Qwen4 只重排 BERT 前十，后面的顺序保留 |
| 覆盖率 | 11,112 条请求完成 Qwen4 打分，3 条候选不足的请求保留 BERT 顺序并计入整体指标 |
| 融合 | 对两份排名各取一半倒数排名分，常数为 60。50/50 同时用于输出层 LoRA 对照与本次线上 B 组 |
| 置信区间 | 按用户做 2,000 次配对重采样，比较同一请求上的 MRR@10 |

开发集选中第 2 轮权重。开发集上的最优排序是注意力 LoRA 单独排序。正式报告同时给出事先保留的等权融合对照。网页用近期阅读构建兴趣查询，公开回放用数据集里的兴趣查询。[Qilin 数据与标注](https://github.com/RED-Search/Qilin) · [数据卡](https://huggingface.co/datasets/THUIR/Qilin)

## 完整结果

| 同批候选上的方案 | MRR@10 | MAP@10 | MRR@10 差值与 95% 区间 |
| :--- | ---: | ---: | :--- |
| 中文 BERT | 0.61451 | 0.49364 | 对照 |
| Qwen4 · 同提示词、未微调 | 0.55719 | 0.44560 | −0.05732 |
| Qwen4 · 输出层 LoRA | 0.59187 | 0.47336 | −0.02264 |
| BERT + 输出层 LoRA · 50/50 | 0.61268 | 0.49099 | −0.00183 [−0.00617, +0.00246] |
| Qwen4 · 注意力层 LoRA | 0.61777 | 0.49458 | +0.00326 [−0.00267, +0.00931] |
| **BERT + 注意力层 LoRA · 50/50** | **0.62000** | **0.49689** | **+0.00549 [+0.00175, +0.00914]** |

等权融合让 **1,916** 条请求的首个命中提升，**1,758** 条下降，**7,441** 条持平。所有方案的 Recall@10 都是 0.80825，因为它们改的是前十的顺序，前十的成员保持一致。论文图文 Qwen2-VL 的 0.63111 复测使用的是前 1,000 条请求，见[同批比较](qilin-baseline-comparison.md)。

## 模型怎么训

以 Qwen4-35B-A3B 的 Q8_0 GGUF 权重为底座，冻结前面的网络。在最后一个全注意力块的 Q、K、V、O 投影中加入 rank-16 LoRA，一共训练 **344,064** 个参数。训练时，模型读到用户兴趣、近期阅读和候选正文，给每个候选预测点击倾向。排序损失鼓励同一次请求中点过的笔记排在未点过的笔记前面。

训练先用原生引擎缓存冻结层的输入，再用 PyTorch 对最后一块做反向传播。正式评测把 LoRA 装回同一原生引擎，读取「是」与「否」的 logit 差来排序。训练使用四张 L40S，跑两轮。两种 LoRA 使用同批早期点击数据。[Qwen4 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [GGUF 底座](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1)

## 线上验收

实验 ID 为 `rec-qwen4-attention-top10-v1`。A 组使用 BERT，B 组使用等权融合。首次随机分组后，同一个浏览器会保持分组。实验覆盖推荐首页的前十条，B 组超时或打分失败时沿用 BERT。

| 检查 | 结果 |
| :--- | :--- |
| 服务与离线回放一致性 | 抽查四个分片共 16 条请求，候选打分和排序一致 |
| 分流与排序 | 两组访问和刷新均符合分组，B 组候选范围保持一致 |
| 浏览器埋点 | 隔离环境实际展示卡片并点开详情，两组曝光、点击成功入库 |
| 回退 | 模拟 LoRA 服务不可用后，B 组恢复到与 A 组相同的 BERT 顺序；上一版可启动并接收切换前已签发的事件 |
| 线上数据 | 上线验收时两组实际曝光、点击均为 0，CTR 待真实流量评估 |

离线 MRR@10 衡量历史点击笔记的排序，线上 CTR 衡量实际曝光后的点击。验收事件写入独立数据库。[服务与查询统计](../engineering.md#推荐-ab-测试)

## 复跑入口

仓库提供训练、推理和报告代码。完整复跑需要公开 Parquet、官方点击标注、文本索引、冻结的 BERT 候选分数，以及用于选轮次的开发回放包。开发包包含推荐请求、对应标注、BERT 分数和时间边界清单。输入与权重指纹记在[机器可读报告](benchmarks/qwen4-attention.json)。[数据下载](../../README.md#数据集与下载) · [BERT 权重训练](qilin-baseline-comparison.md#复跑两轮中文-bert)

| 步骤 | 入口 |
| :--- | :--- |
| 准备点击监督、开发集与固定测试候选 | [prepare.py](../../tools/qwen4_click_tuning/prepare.py) |
| 将二进制请求分成可独立运行的小片 | [chunk.py](../../tools/qwen4_click_tuning/chunk.py) |
| 提取最后一个全注意力块的输入、用原生引擎打分 | [extract.cpp](../../tools/qwen4_click_tuning/extract.cpp) |
| 训练和评估输出层 LoRA 对照 | [fit.py](../../tools/qwen4_click_tuning/fit.py) |
| 训练四个注意力投影并导出 GGUF LoRA，汇总全量评测 | [fit_attention.py](../../tools/qwen4_click_tuning/fit_attention.py) |
| 用原生模型常驻进程提供分数 | [serve_qwen4_attention.py](../../src/backend/online/serve_qwen4_attention.py) |

<details>
<summary>训练和原生重放参数</summary>

在 Linux CUDA 环境中构建 llama.cpp v1.1.1，并确保能加载该版本的 CUDA 后端。Python 环境额外需要 CUDA PyTorch、DuckDB、NumPy 和相同版本的 `gguf-py`，其目录可加入 `PYTHONPATH`。先把下列变量指向自己的模型、数据和产物目录。

```bash
export PYTHONPATH="$PWD/src:$LLAMA_SRC/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
export GGML_BACKEND_PATH="$LLAMA_BUILD/bin"
TOOLS=tools/qwen4_click_tuning
mkdir -p "$RUN"/{data,parts,activations,results,native}
g++ -O3 -std=c++17 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
  "$TOOLS/extract.cpp" -L"$LLAMA_BUILD/bin" -Wl,-rpath,"$LLAMA_BUILD/bin" \
  -lllama -lggml -lggml-base -o "$RUN/extract"

python "$TOOLS/prepare.py" --training "$TRAIN_PARQUET" --prior "$REPLAY_INPUTS" \
  --catalog "$TEXT_INDEX" --qrels "$QRELS" --bert-scores "$BERT_SCORES" --output "$RUN/data"
python "$TOOLS/chunk.py" "$RUN/data" "$RUN/parts"
```

逐个提取开发集和训练集分片。可以把不同分片分配给独立 GPU。冻结层的缓存需要额外磁盘空间。

```bash
for part in "$RUN"/parts/{dev,fit}-*.bin; do
  name="$(basename "${part%.bin}")"
  "$RUN/extract" "$MODEL" "$part" "$RUN/activations/$name.attn" attention
done

torchrun --standalone --nproc-per-node=4 "$TOOLS/fit_attention.py" train \
  --model "$MODEL" --data "$RUN/data" --activations "$RUN/activations" \
  --output "$RUN/results" --native "$RUN/native" --reference "$REFERENCE_NATIVE" \
  --rank 16 --batch 6 --epochs 2 --lr 0.0004

for part in "$RUN"/parts/test-*.bin; do
  name="$(basename "${part%.bin}")"
  "$RUN/extract" "$MODEL" "$part" "$RUN/native/adapted-$name.scores" "$RUN/results/attention-lora.gguf"
done

python "$TOOLS/fit_attention.py" evaluate \
  --model "$MODEL" --data "$RUN/data" --activations "$RUN/activations" \
  --output "$RUN/results" --native "$RUN/native" --reference "$REFERENCE_NATIVE"
```

`REFERENCE_NATIVE` 指向同批测试分片的原生对照结果目录。它包括底座的 `base-*.scores`、输出层 LoRA 的 `adapted-*.scores`，其上一级含输出层实验的 `results/selection.json`。使用同一底座和分片运行原生 worker，底座模式传 `base`，微调模式传输出层实验的 GGUF LoRA 文件。训练与测试提示词和二进制协议共用[线上输入构造](../../src/backend/online/qwen4_attention.py)。

</details>
