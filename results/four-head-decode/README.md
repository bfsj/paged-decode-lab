# 四头 tl.dot 在整模型 decode 中的开销

单张 RTX 4090，Qwen3-4B BF16，36 层。每条请求在首 token 返回后续写 64 个 token，每轮计四条请求的 256 个生成 token，包含输入更新、模型前向、选词和主机读回。每组八轮在同一设备轮换测量。三次实验的设备、比较对象与计时窗见各自协议。

| 实验 | 在相同条件下改变了什么 | 观测结果 |
|---|---|---|
| [缓冲复用](buffers/README.md) | eager 下让四头 dot 的临时张量跨层调用复用 | 每批每步的配对差中位数节省 1.08 ms；复用版本仍比同窗原生 Flash 多 1.29 ms |
| [双方开启 CUDA Graph](cuda-graph/RESULTS.md) | 两边分别建图，保持模型、输入、页表和选词一致 | 四头 dot 的八轮配对吞吐比中位数比原生分页 Flash 高 1.43% |
| [分段长度和当步 KV 写入](kv-append/RESULTS.md) | 比较 64、128、256 三种分段和独立、融合写页，再用相邻长度检验选择 | 256 融合相对同轮较快原生的配对吞吐比，在两组输入上高 1.99%、2.15%。固定 128 分段时，融合的效果随输入变化 |

在仓库根目录运行以下命令。Python 标准库从逐轮计时、输出、页检查和 Nsight 事件复算。临时结果写入系统临时目录。

```sh
python -B results/four-head-decode/verify.py
```

[分段与写页内核](kv-append/backends.py) · [整模型接入和计时](kv-append/study_end.py) · [双方捕获与重放](cuda-graph/run_four.py) · [原有四头算子与运行依赖](measured-sources.tar.gz)

三次测量引用同一份冻结运行依赖。进入相应实验子目录后，将上一级的 measured-sources.tar.gz 解到该子目录新建的 frozen/。其中 upstream/nanovllm 沿用 [nano-vLLM 的 MIT 许可](nano-vllm-LICENSE)。CUDA 重跑需要兼容的 Linux 环境、FlashAttention、本地 Qwen3-4B 权重和空闲显卡。请使用新的输出目录。历史计时、输出账和 GPU 采样保留在 attempt-001/。

缓冲实验的 [SQLite 事件表](buffers/diagnostic-001/decode.sqlite)保留可用于关联的 NVTX 区间、CUDA API 和 kernel 记录。可用[导出程序](buffers/export_profile_events.py)从原始 Nsight SQLite 生成相同口径，再核对逐层和逐步结果。
