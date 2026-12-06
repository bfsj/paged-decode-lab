# 四条独立请求的整模型 decode 复测

本次检验两个问题。第一，原生分页 Flash 与原四头 Triton dot 的整模型吞吐排序能否复现。第二，保持两段 Triton 计算不变，复用每层调用用到的暂存与输出张量，是否缩小同轮对原生的差距。本轮使用独立请求的贪心生成。

## 主测窗口

- 使用上一轮的物理 GPU 0（RTX 4090，UUID 为 GPU-4a162cf8-b89c-c762-3ead-a0646cf6b020）、本地 Qwen3-4B BF16 权重、相同 nano-vLLM 与软件环境。归档中保留设备标识、包版本、模型配置 SHA256、实测源码和监控。
- 三臂为原生分页 Flash、原四头 dot、复用缓冲的四头 dot，均为 eager。模型有 36 层，GPU 池有 24 页，每页 256 token。起始输入由冻结程序生成，逐 token 与原四条输入核对，长度依次为 1024、987、950、913。保留原逻辑请求顺序、乱序页分配（种子 239）、输出预算与计时边界。
- 先一次 Flash 参考历史，每臂再各做固定历史审计和一条完整的预热回放。正式测八轮，每轮三臂，沿用原来的顺序索引。每条请求在 prefill 得到首 token 后再生成 64 步，期间每步都将 token ID 读回主机。每轮每臂完成 256 个计时范围内的 token。
- 主指标为 256 除以全部 64 步的主机墙钟秒数。另算单批平均一步毫秒数（64 步总耗时 / 64）。保留三臂逐轮值，差值在一轮内配对后再取中位数和极差。四头 dot 与 Flash 若仍是八轮同方向，则记录排序复现；缓冲复用与原 dot 同样比较，同时报告相对 Flash 的剩余差距。复用组的连续自由输出与原 dot 逐条逐 token 核对，固定历史也与 Flash 对照。
- 每次占卡都重新通过原监控程序的门禁，连续 15 次预检零利用率且无可见计算进程。正式运行保留利用率、显存、可见进程及其归属。检测到无法归因的同卡进程则中断自己的测量，原件单独留存。

## 诊断窗口

在主测后单独采集 Nsight Systems CUDA/NVTX 时间线。用同一批输入、同一 eager 后端，标记真实的 decode 步与其中的注意力调用。通过主机标记和 CUDA 发射的 correlation ID 对应到 GPU 活动，主核与归并分别统计；有重叠的 CPU 与 GPU 时段不能相加。记录诊断窗口的步数、顺序、计时器及开销限制。正式吞吐只由没有 profiler 的八轮给出。常驻缓冲的效果包含分配调用、张量对象管理、分配器复用与地址稳定性，无法直接折算成物理显存分配次数。

## 归档与复跑

冻结源码来自上一轮的 `measured-sources.tar.gz`（SHA256 `49cf18517e51b61d79969558eaeae0a949832d02f449eaa66592f2c01603b6f2`）。将它解入当前目录的 `frozen/`。首次运行在空的输出路径执行，脚本会创建目录。默认设备、解释器和模型路径使用 Qulab 本次配置，可用 `DEVICE`、`PYTHON_BIN`、`MODEL` 指定。

```bash
mkdir frozen
tar -xzf ../measured-sources.tar.gz -C frozen
bash launch.sh timed rerun-timed
bash launch.sh profile rerun-profile "$PWD/rerun-timed/independent-prompts.json"
```
