"""批量对比运行器：支持增量落盘、断点续跑（--skip-existing）与多维 sweep 元数据导出。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, "/home/xyz/CISC8003")

from src.benchmark_runner import run_single_experiment
from src.scheduler import SchedulerConfig
from src.vllm_manager import VLLMServerConfig
from src.workload import WorkloadConfig, generate_workload, load_workload, save_workload, summarize_workload


def _save_table(rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "comparison_table.csv", index=False)
    (out_dir / "comparison_table.md").write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-policy / multi-point comparison suite")
    parser.add_argument("--config", required=True, help="Suite YAML path")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of run names")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs already recorded in comparison_table.csv")
    args = parser.parse_args()

    suite = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    suite_id = suite["suite_id"]
    phase = suite.get("phase", "04_main_experiments")
    default_rq = suite.get("research_question", "RQ1-RQ3")
    out_dir = Path("/home/xyz/CISC8003/results") / f"suite_{suite_id}"

    rows: list[dict] = []
    done_names: set[str] = set()
    csv_path = out_dir / "comparison_table.csv"
    if args.skip_existing and csv_path.exists():
        existing_df = pd.read_csv(csv_path)
        rows = existing_df.to_dict(orient="records")
        done_names = {str(r["name"]) for r in rows}
        print(f"[INFO] Loaded {len(rows)} existing runs from {csv_path}")

    default_trace = suite.get("workload_trace")
    default_w_cfg = suite.get("workload")
    if default_trace and default_w_cfg:
        tp = Path(default_trace)
        if not tp.exists():
            reqs = generate_workload(WorkloadConfig(**default_w_cfg))
            save_workload(reqs, tp)
            print(f"[INFO] Generated shared trace {tp}: {summarize_workload(reqs)}")

    base_vllm = dict(suite["base_vllm"])
    slo_cfg = suite.get("slo", {})
    slo_ttft = float(slo_cfg.get("ttft_sec", 1.5))
    slo_tpot = float(slo_cfg.get("tpot_sec", 0.05))
    proxy_port = int(suite.get("proxy_port", 18080))

    for run in suite["runs"]:
        name = run["name"]
        if args.only and name not in args.only:
            continue
        if name in done_names:
            print(f"[SKIP] {name} already completed in {csv_path}")
            continue

        trace_path = Path(run.get("workload_trace", default_trace))
        w_dict = dict(default_w_cfg or {})
        w_dict.update(run.get("workload_overrides", {}))
        if not trace_path.exists():
            reqs = generate_workload(WorkloadConfig(**w_dict))
            save_workload(reqs, trace_path)
            w_summary = summarize_workload(reqs)
            print(f"[INFO] Generated trace {trace_path}: {w_summary}")
        else:
            w_summary = summarize_workload(load_workload(trace_path))

        exp_id = f"exp_{suite_id}_{name}_{time.strftime('%Y%m%d_%H%M')}"
        vllm_params = {**base_vllm, **run.get("vllm_overrides", {})}
        sched_params = dict(run["scheduler"])

        print(f"\n========== Running {exp_id} ==========")
        summary = run_single_experiment(
            exp_id=exp_id,
            phase=phase,
            research_question=run.get("research_question", default_rq),
            workload_trace_path=trace_path,
            vllm_cfg=VLLMServerConfig(**vllm_params),
            sched_cfg=SchedulerConfig(**sched_params),
            slo_ttft_sec=slo_ttft,
            slo_tpot_sec=slo_tpot,
            proxy_port=proxy_port,
        )

        row = {
            "suite_id": suite_id,
            "name": name,
            "exp_id": exp_id,
            "model": vllm_params.get("model"),
            "gpu_mem_util": vllm_params.get("gpu_memory_utilization"),
            "kv_cache_tokens": summary.get("vllm_kv_capacity", {}).get("kv_cache_tokens"),
            "num_requests": w_dict.get("num_requests"),
            "num_hot_docs": w_dict.get("num_hot_docs"),
            "distinct_hot_groups": w_summary.get("distinct_hot_groups"),
            "cold_ratio": w_dict.get("cold_ratio"),
            "skew_mode": w_dict.get("skew_mode"),
            "zipf_alpha": w_dict.get("zipf_alpha"),
            "arrival_mode": w_dict.get("arrival_mode"),
            "mean_qps": w_dict.get("mean_qps"),
            "seed": w_dict.get("seed"),
            "policy": sched_params.get("policy"),
            "apc": vllm_params.get("enable_prefix_caching"),
            "adaptive_admission": sched_params.get("adaptive_admission", False),
            "max_in_flight": sched_params.get("max_in_flight"),
            "min_in_flight": sched_params.get("min_in_flight"),
            "elastic_max_in_flight": sched_params.get("elastic_max_in_flight"),
            "age_cap_sec": sched_params.get("age_cap_sec"),
            "succeeded": summary["succeeded"],
            "failed": summary["failed"],
            "wall_sec": summary["total_wall_sec"],
            "throughput_req_s": summary["throughput_req_s"],
            "output_tok_s": summary["output_tok_s"],
            "slo_goodput_req_s": summary["slo_goodput_req_s"],
            "slo_pass_rate": summary["overall"]["slo_pass_rate"],
            "ttft_p50": summary["overall"]["ttft_sec"]["p50"],
            "ttft_p95": summary["overall"]["ttft_sec"]["p95"],
            "ttft_p99": summary["overall"]["ttft_sec"]["p99"],
            "ttft_mean": summary["overall"]["ttft_sec"]["mean"],
            "q_wait_mean": summary["overall"]["queue_wait_sec"]["mean"],
            "srv_ttft_mean": summary["overall"]["server_ttft_sec"]["mean"],
            "rag_ttft_p50": summary["rag_shared"]["ttft_sec"]["p50"],
            "rag_ttft_p99": summary["rag_shared"]["ttft_sec"]["p99"],
            "cold_ttft_p50": summary["cold_chat"]["ttft_sec"]["p50"],
            "cold_ttft_p99": summary["cold_chat"]["ttft_sec"]["p99"],
            "tpot_p50": summary["overall"]["tpot_sec"]["p50"],
            "tpot_p99": summary["overall"]["tpot_sec"]["p99"],
            "e2e_p50": summary["overall"]["e2e_sec"]["p50"],
            "e2e_p99": summary["overall"]["e2e_sec"]["p99"],
            "prefix_hit_rate": summary["engine_kv_metrics"]["prefix_cache_hit_rate"],
            "kv_usage_mean": summary["engine_kv_metrics"]["gpu_kv_usage_mean"],
            "kv_usage_peak": summary["engine_kv_metrics"]["gpu_kv_usage_peak"],
            "vllm_waiting_peak": summary["engine_kv_metrics"]["vllm_waiting_peak"],
            "jains_ttft_all": summary["fairness"]["jains_ttft_all"],
            "cold_rag_ratio": summary["fairness"]["cold_to_rag_ttft_ratio"],
            "age_promotions": summary["gateway_stats"]["age_promotions"],
            "max_queue_depth": summary["gateway_stats"]["max_queue_depth"],
            "decision_ms_mean": summary["gateway_stats"]["mean_decision_overhead_ms"],
        }
        rows.append(row)
        done_names.add(name)
        _save_table(rows, out_dir)
        print(json.dumps({k: row[k] for k in ("name", "throughput_req_s", "slo_goodput_req_s", "prefix_hit_rate", "ttft_p50", "ttft_p99", "cold_ttft_p99", "age_promotions")}, indent=2))

    if rows:
        print(f"\n[DONE] Suite summary saved to {out_dir}")


if __name__ == "__main__":
    main()
