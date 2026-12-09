# Paged Decode Attention Lab

在生成下一个 token 时，Triton 内核沿请求的页表读取 K/V，按有效长度计算分组查询注意力（GQA）。仓库提供串行遍历和分块并行两种实现，与连续存储的 FlashAttention、分页 FlashAttention 和先收集 K/V 再计算的路径对照。[算子实现](paged_decode.py) · [单层基准](benchmark.py)

## 四个查询头的整模型 decode

在 Qwen3-4B 的 36 层接入四头 Triton `tl.dot`，沿页表读取 K/V，分别测量临时缓冲复用、原生与 Triton 同时开启 CUDA Graph、分段长度与当前词写页。RTX 4090、BF16、batch 4，每条请求在首 token 后自由生成 64 步。在两组约 1K 的固定输入上，256-token 分段融合写页相对同轮较快的原生分页 Flash，整模型吞吐差的八轮中位数分别为 **+1.99% 和 +2.15%**。分段 128 时融合的收益随输入变化。[逐轮数据、正确性与复算入口](results/four-head-decode/README.md)

## Beam Search 的共享前缀

同一段长输入分出多个短候选后，分别测量共享前缀存储、四头 dot、跨候选合并计算。Qwen3-4B BF16、2,048 个输入 token、32 个候选、搜索深度 4，固定单头实现，共享存储相对私有副本的整请求墙钟每轮省时中位数为 11.08 ms。另一组固定共享布局的八轮对照中，从逐 Beam dot 改为跨四 Beam dot 又节省 1.22 ms；在 1,024 × 32 上这一步的中位差为 +0.05 ms。两种 dot 在所有档位的有序候选一致，最大档与 dense Flash 的最终候选集合重合 31/32。两组实验各有独立配对基线。[存储布局实验](results/4090-beam/README.md) · [整模型三臂对照](results/four-head-decode/beam-search/README.md)

从仓库根目录执行 `python -B verify_beam.py` 即可用标准库复算两组归档。

## 单层基准

在 RTX 4090 上，batch 4、最长上下文 1,024 时，每次单层 decode attention 的八轮中位数如下。每轮对同一组输入分别执行五条路径，每条路径调用 512 次。

| 路径 | 每次调用（µs） |
| --- | ---: |
| FlashAttention，连续 K/V | 14.57 |
| FlashAttention，分页 K/V | 14.89 |
| Triton，串行遍历 | 45.47 |
| Triton，分块计算后归并 | 25.35 |
| 收集分页 K/V 后调用连续 FlashAttention | 36.71 |

分块缩短了串行遍历时间，同时引入一次中间结果写入和归并。上表的分块实现仍慢于原生分页路径。不同 batch 和上下文长度的结果见[汇总表](results/4090-4b/summary.csv)和[原始计时](results/4090-4b/micro/timing.jsonl)。

## 模型校验与时间线

在 Qwen3-4B 的 36 层接入分页内核。固定同一段历史，在 32 个位置分别取下一 token；Triton、原生分页 Flash 和完整重算的首选 token 在这 32 处一致。该测试只比较给定历史上的一次选择。[模型探针](model_probe.py) · [固定历史记录](results/4090-4b/profile/model.json)

从仓库根目录运行以下命令可离线复算已有记录。Python 标准库即可运行；脚本会重新写出对应的汇总文件。

```sh
python -B summarize.py results/4090-4b
python -B check_profile.py results/4090-4b/profile
```

第二条命令按 NVTX 区间核对 Nsight Systems 的 kernel 调用次数和耗时，并与 Kineto 记录交叉检查。公开的 SQLite 文件保留五个测量区间、264 次 kernel 调用的相对起止纳秒和内核名。完整系统报告保存在采集端；导出过程只读取这两类事件，不导出采集主机的会话环境。[时间线导出程序](export_timeline.py) · [时间线 SQLite](results/4090-4b/profile/decode.sqlite) · [逐区间统计](results/4090-4b/profile/range-kernels.csv)

实测源码及单层数据的 SHA-256 见[测量清单](results/4090-4b/source-micro.sha256)，公开时间线和模型记录的 SHA-256 见[profiling 清单](results/4090-4b/profile.sha256)。重新采集 GPU 时间线的命令见[采集脚本](profile_model.sh)。
