"""Validate a completed capture and report end-to-end paired results in Chinese."""
from pathlib import Path
import argparse
import json

from analyze import ARMS, analyze


def report(run):
    root = Path(__file__).resolve().parent
    data = analyze(run, root/"previous", root/"independent-prompts.json")
    pair = data["paired"]["reuse_graph vs flash_graph"]
    bands = pair["summary"]
    m = data["monitor"]
    lines = [
        "# 四条请求的 Flash 与四头 dot 整模型对照",
        "",
        f"Qwen3-4B BF16、RTX 4090（物理 GPU {m['device']}，{m['gpu_uuid']}）。四条请求的输入长度为 1024、987、950、913。每条在返回首 token 后自由生成 64 步，每轮每臂计时 256 个 token。预热和 Graph 首次捕获另计。",
        "",
        "| 八轮中位数 | token/s | 平均每步 ms |",
        "|---|---:|---:|",
    ]
    display = {"flash_eager":"原生 Flash · eager", "flash_graph":"原生 Flash · Graph",
               "reuse_eager":"复用四头 dot · eager", "reuse_graph":"复用四头 dot · Graph"}
    for arm, metrics in data["by_arm"].items():
        lines.append(f"| {display[arm]} | {metrics['tok_s']['median']:.2f} | {metrics['batch_step_ms']['median']:.3f} |")
    lines += ["", "两边都开 Graph 后，以下差值统一为复用四头 dot 减原生 Flash，先按轮配对再汇总。表中两列各自的中位数相减，与八个同轮差的中位数可以不同。", ""]
    for field, unit in (("delta_tok_s","token/s"),("delta_batch_step_ms","ms/步")):
        b = bands[field]
        lines.append(f"- 配对差 {b['median']:+.3f} {unit}，逐轮范围 {b['min']:+.3f} 至 {b['max']:+.3f}。")
    r = bands["speedup"]
    lines.append(f"- 配对相对吞吐差 {(r['median']-1)*100:+.2f}%（{(r['min']-1)*100:+.2f}% 至 {(r['max']-1)*100:+.2f}%），四头 dot 更快 {pair['faster_rounds']}/8 轮。")
    for backend in ("flash","reuse"):
        b=data["paired"][f"{backend}_graph vs {backend}_eager"]["summary"]["speedup"]
        lines.append(f"- {backend} 同后端从 eager 切换至 Graph 的配对吞吐比为 {b['median']:.3f}×（{b['min']:.3f}–{b['max']:.3f}）。")
    lines += ["", "| 轮次 | Flash eager | Flash Graph | 四头 dot eager | 四头 dot Graph | Graph 配对差，token/s |",
              "|---:|---:|---:|---:|---:|---:|"]
    for trial, arms in data["per_round"].items():
        row=" | ".join(f"{arms[a]['tok_s']:.2f}" for a in ARMS)
        delta = pair["per_round"][trial]["delta_tok_s"]
        lines.append(f"| {trial} | {row} | {delta:+.2f} |")
    eager=data["paired"]["reuse_eager vs flash_eager"]
    e=eager["summary"]["delta_tok_s"]
    lines.append("")
    lines.append(f"eager 下两后端的同轮吞吐差中位数为 {e['median']:+.2f} token/s，范围 {e['min']:+.2f} 至 {e['max']:+.2f}，四头 dot 更快 {eager['faster_rounds']}/8 轮。本表保留全部轮次。两种运行模式的波动程度要分开解释；同批请求重复八轮只能检验这个窗口下的结果。")
    if not data["previous_eager"]["same_physical_gpu"]:
        lines.append("本次四组共用一张物理卡，上次复用缓冲的 eager 实验使用另一张同型号卡。两次实验间的数值单列，本轮差值只在本次八轮内部配对。")
    lines += ["","### 输出核对","",
              "固定历史审计在两种物理页排列下分别进行，每种 4 × 64 个选择。自由生成另按完整序列比较，位置 0 是 prefill 产生的首 token，1–64 是计时的 decode 步。", ""]
    for seed, record in data["fixed_history_by_page_seed"].items():
        for arm in ("flash_graph","reuse_eager","reuse_graph"):
            v=record["vs_flash_reference"][arm]
            s=f"- 页种子 {seed}，{arm} 与 Flash 参考 top-1 相同 {v['top1_equal']}/256，全词表最大绝对 logits 差 {v['max_abs_logit_error']:.6g}"
            if arm.endswith("_graph"):
                own=v["vs_own_eager"]
                s+=f"；与同后端 eager 相同 {own['top1_equal']}/256，最大绝对差 {own['max_abs_logit_error']:.6g}"
            lines.append(s+"。")
    for which, result in data["paired"].items():
        counts=[r["fully_equal_sequences"] for r in result["free_output_by_round"].values()]
        lines.append(f"- {which}：每轮四条自由输出中，完整相同的条数依次为 "+", ".join(map(str,counts))+"。")
        for trial, row in result["free_output_by_round"].items():
            if row["fully_equal_sequences"]!=4:
                lines.append(f"  - 第 {trial} 轮，四条请求首次差异位置 {json.dumps(row['first_difference_index'])}。")
    lines += ["","### 捕获与证据",""]
    for name, rec in data["device_captures"].items():
        lines.append(f"- {name}：独立捕获 batch 4、五列页表。预热前向和捕获合计 {rec['init_ms']:.1f} ms，捕获段 {rec['capture_ms']:.1f} ms。每次正式回放均已核对，共 {data['measured_replays_by_graph_arm'][name+'_graph']} 次。")
    lines += [f"- 连续 {m['idle_samples']} 个空闲预检和 {m['run_samples']} 个运行样本，最大采样间隔 {m['max_sample_gap_s']:.2f} 秒，监控范围内未检测到同卡外部计算进程。", "",
              f"[逐轮时间与自由输出]({run.name}/timing.jsonl) · [逐步选词、logits 差与页表]({run.name}/audit.jsonl) · [完整汇总](summary.json) · [协议](PROTOCOL.md)", "",
              f"从本目录运行 `python -B analyze.py {run.name}` 可用 CPU 离线复算。"]
    (root/"summary.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    (root/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    report(parser.parse_args().run.resolve())
