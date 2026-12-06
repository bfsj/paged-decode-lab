# 原生 Flash 和四头 dot 的 eager / CUDA Graph 整模型对照

问题是把两边的运行方式都切到 CUDA Graph 后，同一批四个请求的持续生成速度还差多少。四组均使用固定 nano-vLLM、Qwen3-4B BF16 和真实 36 层模型。自写后端沿用上一轮的四个临时张量复用方式；原生使用相同版本的分页 FlashAttention。

## 比较口径

- 输入逐 token 沿用上一轮（1,024、987、950、913 个 token），每条在 prefill 的首 token 后再生成 64 步。正式轨迹采用上一轮随机物理页种子 239，每轮每组从相同的输入重新 prefill。首个 decode 步四条请求的有效长度为 1,025、988、951、914；显存池 24 页，页长 256。五列页表能容纳这批请求的每个生成步。
- Flash eager、Flash Graph、四头 dot eager、四头 dot Graph 全部在同一张 RTX 4090 上运行。选择空闲卡时优先选上次使用的物理 GPU 0；若其他同型号卡先空闲，四组一起在该卡上跑，记录 UUID。进场前连续 15 次零利用率、没有可见计算进程；实验里记录 GPU 利用率、显存与进程归属，观察到外部计算进程则放弃该窗口并单独保留。所有卡都忙时仅在 CPU 上轮询。采样间隙内的短时活动可能遗漏。
- 按后端分别捕获 batch 4、表宽 5 的模型前向，各保留自己的 CUDA Graph、静态输入和输出。准备新 token、位置、KV 写槽、长度和物理页表后再重放，词表投影、选词、读回以及主机追加 token 计入每步墙钟。捕获一次性时间和内存单列。
- 四臂分别预热，主测八轮，每轮包含全部四臂，轮换先后顺序。每臂每轮吞吐为 256 / 最后一个 decode token 返回时的累计秒数；平均每步毫秒数为该墙钟毫秒数 / 64。先报告各臂中位数，再按同轮计算 dot(Graph) 减 Flash(Graph) 的绝对差、相对差、极差和胜场。报告同一后端切换模式的速度比。
- 固定参考历史下，核对每步的静态输入、页表、写槽、输出 top-1 和 logits；在相同 token 历史上核对同一后端两种模式，再对照原生。自由生成单独比较每条请求的完整 token 序列，遇到分叉保留请求编号、首次位置及比较双方。每轮验证 eager 经过 36 × 64 次 Python 注意力调用，Graph 重放 64 次。相同输入的重复轮次用于观察波动。

## 实机命令

在 Linux 的独立目录放好本实验文件及冻结源码归档。模型与运行库使用上一轮环境。

```bash
mkdir frozen
tar -xzf ../measured-sources.tar.gz -C frozen
/home/optics/miniforge3/envs/JD_Pro/bin/python -Bs when_idle.py --model /data/optics/JD/SN/models/Qwen3-4B
```

准入程序将记录卡状态的 `availability.jsonl` 与每次尝试的 `attempt-NNN` 分开保存。每次启动的实际命令保存在该目录的 `monitor-result.json`。完整一轮成功后，在根目录生成 `completed.json`。
