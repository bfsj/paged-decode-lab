# Qwen3-4B 四头 dot 的整模型与共享前缀实验

同一张 RTX 4090，BF16，36 层，eager。使用冻结的 nano-vLLM 模型执行路径。三种方法在每个形状分别预热，八轮换序。独立请求和 Beam 搜索采用不同的缓存布局与计时口径，两组结果分别比较。

## 独立请求的整模型 decode

四条不同的合成 prompt，长度为 1024、987、950、913，使用打乱的真实物理页。首次 prefill 返回首 token 后开始计时，继续自由贪心生成 64 步，每步将 token ID 送回主机，计时含模型所有层、输入整理、页写入、选词及主机同步。每轮每臂 256 个 decode token。Triton 两臂使用 tile 32、相同分段及归并，临时缓冲按层调用分配。

| 后端 | 八轮吞吐中位数，token/s |
|---|---:|
| 原生分页 Flash | 176.12 |
| 四头广播 | 157.71 |
| 四头 dot | 157.99 |

dot 相对广播的八轮配对差中位数为 +0.61 token/s，范围 −0.15 至 +1.34，七轮更快。固定 Flash 历史时，两种 Triton 均有 256/256 个 top-1 与 Flash 相同。自由生成时，每轮四条序列均逐 token 相同。logits 有差异，dot 对 Flash 的最大绝对差为 1.21875。重复使用同一组 prompt，只支持该负载下的判断。

## 共享前缀的 Beam 搜索

同一自写工单 prompt 分出 8 或 32 条候选。三臂使用相同的共享前缀、私有后缀布局和 FP32 分段归并。旧实现每次处理一条 Beam 的四个查询头。逐 Beam dot 使用相同的四个有效行，跨四 Beam dot 在前缀上合并 16 个有效行，两版 dot 的后缀均逐 Beam 计算。整请求墙钟从 prefill 开始，包含根节点选词、三个整模型 decode 步、候选筛选、后缀重排及候选路径回传。固定搜索深度四，不因 EOS 提前结束。

| 前缀 × Beam 宽 | 四头广播 ms | 逐 Beam dot ms | 跨四 Beam dot ms | 跨四减逐 Beam 的同轮差中位数 ms | 跨四更快轮数 |
|---|---:|---:|---:|---:|---:|
| 1024 × 8 | 101.91 | 100.69 | 100.79 | −0.14 | 5/8 |
| 1024 × 32 | 115.33 | 103.52 | 103.50 | +0.05 | 3/8 |
| 2048 × 8 | 158.33 | 145.48 | 145.09 | −0.19 | 6/8 |
| 2048 × 32 | 201.18 | 153.89 | 152.73 | −1.22 | 8/8 |

前三个耗时列各自先取中位数。配对列先在每轮做差，再取中位数。2048 × 32 下跨四 Beam 每轮省 1.03 至 1.99 ms。逐 Beam dot 相对广播同轮中位数省 47.15 ms。两者的差值对应不同的改动。设备事件测得该形状三个模型 decode 步及选词、重排的中位数分别为 89.02、41.27、40.16 ms。

三个实现各过三组独立 FP64 算子参考，含跨页长度及不同后缀内容。阈值 atol=0.012、rtol=0.015，最大绝对误差为 0.001081。自由 Beam 搜索时，两种 dot 在 4 档 × 8 轮均给出相同有序候选。与拼接 K/V 的 dense Flash 参考比较，dot 的最终候选集合重合数依表依次为 8/8、32/32、8/8、31/32。原广播在最后一档也为 31/32。固定参考候选历史另存逐步分数误差；对分叉原因未做独立归因。

## 数据和复测

原始输出在 [attempt-001](attempt-001/)，[summary.json](summary.json) 保留各配置的配对范围与一致性记录。本地用 `python analyze.py attempt-001` 可重新生成汇总。远端实测目录为 `/data/optics/JD/SN/dot-model-beam-987FEznB/attempt-001`。15 次连续空闲采样后开测，全窗 109 次采样，最大间隔 1.20 秒，未观察到同卡外部计算进程。进程级采样难以排除短于采样间隔的短任务。

在有同版本依赖、Qwen3-4B 本地权重的 Linux 机器上，将 [冻结源码](../measured-sources.tar.gz) 解入空目录，设置 Python 路径后从独立结果目录运行。将示例 GPU 编号和模型路径替换成实际值。

```bash
tar -xzf ../measured-sources.tar.gz
src=$PWD
mkdir rerun
cd rerun
export PYTHONPATH="$src:$src/upstream" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
python -Bs "$src/profile_watch.py" --device 0 -- python -Bs "$src/measure.py" --model /data/optics/JD/SN/models/Qwen3-4B
python "$src/analyze.py" .
```

环境包版本、模型配置摘要及引擎源码散列见 [environment.json](attempt-001/environment.json)。源码包 SHA256 为 `49cf18517e51b61d79969558eaeae0a949832d02f449eaa66592f2c01603b6f2`。
