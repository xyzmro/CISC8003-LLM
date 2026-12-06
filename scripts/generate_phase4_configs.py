"""生成 Phase 4 全套实验配置（E1 负载扫频、E2 工作集抖动悬崖、E3 消融与退化边界、E4 突发性/尺度/多随机种子）。"""

from __future__ import annotations

from pathlib import Path
import yaml

CFG_DIR = Path("/home/xyz/CISC8003/configs")


def base_workload(**overrides) -> dict:
    w = {
        "num_requests": 240,
        "num_hot_docs": 28,
        "cold_ratio": 0.20,
        "skew_mode": "uniform",
        "zipf_alpha": 0.0,
        "arrival_mode": "burstgpt",
        "mean_qps": 16.0,
        "rag_max_tokens": 80,
        "cold_max_tokens": 80,
        "min_doc_chars": 7500,
        "max_doc_chars": 11000,
        "seed": 101,
    }
    w.update(overrides)
    return w


def base_vllm(util: float = 0.38) -> dict:
    return {
        "model": "google/gemma-3-4b-it",
        "host": "127.0.0.1",
        "port": 18001,
        "dtype": "bfloat16",
        "max_model_len": 4096,
        "gpu_memory_utilization": util,
        "max_num_seqs": 64,
        "enable_prefix_caching": True,
        "scheduling_policy": "priority",
        "attention_backend": "TRITON_ATTN",
        "is_multimodal_vlm": True,
    }


def policy_specs(
    shadow_blocks: int = 240,
    static_w: int = 8,
    min_w: int = 8,
    elastic_w: int = 14,
    age_cap: float | None = 2.0,
    promotion_stride: int = 4,
) -> dict[str, tuple[dict, dict]]:
    return {
        "no_apc_fcfs": (
            {"enable_prefix_caching": False},
            {"policy": "fcfs", "max_in_flight": None, "use_vllm_priority": False},
        ),
        "apc_fcfs": (
            {},
            {"policy": "fcfs", "max_in_flight": None, "use_vllm_priority": False},
        ),
        "apc_sjf": (
            {},
            {"policy": "sjf", "max_in_flight": static_w, "use_vllm_priority": False},
        ),
        "apc_greedy_prefix": (
            {},
            {
                "policy": "greedy_prefix",
                "max_in_flight": static_w,
                "shadow_capacity_blocks": shadow_blocks,
                "age_cap_sec": None,
                "use_vllm_priority": True,
            },
        ),
        "prefsched_adaptive": (
            {},
            {
                "policy": "prefsched",
                "adaptive_admission": True,
                "min_in_flight": min_w,
                "elastic_max_in_flight": elastic_w,
                "kv_low_watermark": 0.35,
                "kv_high_watermark": 0.65,
                "shadow_capacity_blocks": shadow_blocks,
                "w_hit": 10.0,
                "w_peer": 6.0,
                "w_age": 4.0,
                "age_cap_sec": age_cap,
                "promotion_stride": promotion_stride,
                "use_vllm_priority": True,
            },
        ),
    }


def build_e1() -> dict:
    specs = policy_specs()
    runs = []
    for qps in [6, 10, 14, 16, 20]:
        trace = f"/home/xyz/CISC8003/data/traces/e1_d28_qps{qps}_burst.jsonl"
        for pol in ("no_apc_fcfs", "apc_fcfs", "apc_sjf", "apc_greedy_prefix", "prefsched_adaptive"):
            v_ovr, sched = specs[pol]
            runs.append({
                "name": f"qps{qps}_{pol}",
                "research_question": "RQ1-RQ2",
                "workload_trace": trace,
                "workload_overrides": {"mean_qps": float(qps)},
                "vllm_overrides": v_ovr,
                "scheduler": sched,
            })
        if qps in (14, 16, 20):
            # 保留 stride=4 命名对比，并在后面另行保存 prefsched_hardcap_qps* 作为过载退化消融
            _, hard_sched = policy_specs(promotion_stride=1)["prefsched_adaptive"]
            runs.append({
                "name": f"qps{qps}_prefsched_hardcap",
                "research_question": "RQ3",
                "workload_trace": trace,
                "workload_overrides": {"mean_qps": float(qps)},
                "vllm_overrides": {},
                "scheduler": hard_sched,
            })
    return {
        "suite_id": "e1_qps_sweep",
        "phase": "04_main_experiments",
        "research_question": "RQ1-RQ2",
        "proxy_port": 18080,
        "workload": base_workload(),
        "slo": {"ttft_sec": 1.5, "tpot_sec": 0.05},
        "base_vllm": base_vllm(0.38),
        "runs": runs,
    }


def build_e2() -> dict:
    specs = policy_specs()
    runs = []
    for d in [8, 16, 28, 44]:
        trace = f"/home/xyz/CISC8003/data/traces/e2_d{d}_uniform_qps16.jsonl"
        for pol in ("apc_fcfs", "apc_greedy_prefix", "prefsched_adaptive"):
            v_ovr, sched = specs[pol]
            runs.append({
                "name": f"uniform_d{d}_{pol}",
                "research_question": "RQ1-RQ3",
                "workload_trace": trace,
                "workload_overrides": {"num_hot_docs": d, "skew_mode": "uniform", "zipf_alpha": 0.0},
                "vllm_overrides": v_ovr,
                "scheduler": sched,
            })
    for d in [28, 44]:
        trace = f"/home/xyz/CISC8003/data/traces/e2_d{d}_zipf10_qps16.jsonl"
        for pol in ("apc_fcfs", "apc_greedy_prefix", "prefsched_adaptive"):
            v_ovr, sched = specs[pol]
            runs.append({
                "name": f"zipf_d{d}_{pol}",
                "research_question": "RQ1-RQ3",
                "workload_trace": trace,
                "workload_overrides": {"num_hot_docs": d, "skew_mode": "zipf", "zipf_alpha": 1.0},
                "vllm_overrides": v_ovr,
                "scheduler": sched,
            })
    return {
        "suite_id": "e2_workingset_cliff",
        "phase": "04_main_experiments",
        "research_question": "RQ1-RQ3",
        "proxy_port": 18080,
        "workload": base_workload(mean_qps=16.0),
        "slo": {"ttft_sec": 1.5, "tpot_sec": 0.05},
        "base_vllm": base_vllm(0.38),
        "runs": runs,
    }


def build_e3() -> dict:
    specs = policy_specs()
    main_trace = "/home/xyz/CISC8003/data/traces/e1_d28_qps16_burst.jsonl"
    runs = []

    # Part A: age_cap_sec Pareto sweep on prefsched_adaptive
    for cap in [0.75, 1.5, 2.0, 4.0, None]:
        cap_label = "inf" if cap is None else str(cap).replace(".", "p")
        _, sched = policy_specs(age_cap=cap)["prefsched_adaptive"]
        runs.append({
            "name": f"agecap_{cap_label}",
            "research_question": "RQ2",
            "workload_trace": main_trace,
            "vllm_overrides": {},
            "scheduler": sched,
        })

    # Part B: Static window size sweep W in {6, 8, 12, 16}
    for w in [6, 8, 12, 16]:
        runs.append({
            "name": f"static_w{w}_age2",
            "research_question": "RQ2-RQ3",
            "workload_trace": main_trace,
            "vllm_overrides": {},
            "scheduler": {
                "policy": "prefsched",
                "adaptive_admission": False,
                "max_in_flight": w,
                "shadow_capacity_blocks": 240,
                "w_hit": 10.0,
                "w_peer": 6.0,
                "w_age": 2.0,
                "age_cap_sec": 2.0,
                "use_vllm_priority": True,
            },
        })

    # Part C: Zero-sharing degradation boundary (cold_ratio=1.0)
    cold_trace = "/home/xyz/CISC8003/data/traces/e3_cold100_qps16.jsonl"
    runs.extend([
        {
            "name": "zeroshar_apc_fcfs",
            "research_question": "RQ3",
            "workload_trace": cold_trace,
            "workload_overrides": {"num_hot_docs": 4, "cold_ratio": 1.0},
            "vllm_overrides": {},
            "scheduler": specs["apc_fcfs"][1],
        },
        {
            "name": "zeroshar_static_w8",
            "research_question": "RQ3",
            "workload_trace": cold_trace,
            "workload_overrides": {"num_hot_docs": 4, "cold_ratio": 1.0},
            "vllm_overrides": {},
            "scheduler": {
                "policy": "prefsched",
                "adaptive_admission": False,
                "max_in_flight": 8,
                "shadow_capacity_blocks": 240,
                "age_cap_sec": 2.0,
                "use_vllm_priority": True,
            },
        },
        {
            "name": "zeroshar_prefsched_adaptive",
            "research_question": "RQ3",
            "workload_trace": cold_trace,
            "workload_overrides": {"num_hot_docs": 4, "cold_ratio": 1.0},
            "vllm_overrides": {},
            "scheduler": specs["prefsched_adaptive"][1],
        },
    ])

    return {
        "suite_id": "e3_ablations",
        "phase": "04_main_experiments",
        "research_question": "RQ2-RQ3",
        "proxy_port": 18080,
        "workload": base_workload(mean_qps=16.0),
        "slo": {"ttft_sec": 1.5, "tpot_sec": 0.05},
        "base_vllm": base_vllm(0.38),
        "runs": runs,
    }


def build_e4() -> dict:
    specs = policy_specs()
    runs = []

    # Part A: Poisson vs BurstGPT arrival comparison
    poisson_trace = "/home/xyz/CISC8003/data/traces/e4_poisson_d28_qps16.jsonl"
    for pol in ("no_apc_fcfs", "apc_fcfs", "apc_greedy_prefix", "prefsched_adaptive"):
        v_ovr, sched = specs[pol]
        runs.append({
            "name": f"poisson_{pol}",
            "research_question": "RQ1-RQ2",
            "workload_trace": poisson_trace,
            "workload_overrides": {"arrival_mode": "poisson", "mean_qps": 16.0},
            "vllm_overrides": v_ovr,
            "scheduler": sched,
        })

    # Part B: Larger KV scale (util=0.55 ~48k tokens, D=48, QPS=16)
    scale_trace = "/home/xyz/CISC8003/data/traces/e4_scale_util055_d48_qps16.jsonl"
    scale_specs = policy_specs(shadow_blocks=620, static_w=12, min_w=10, elastic_w=20, age_cap=2.0)
    for pol in ("no_apc_fcfs", "apc_fcfs", "apc_greedy_prefix", "prefsched_adaptive"):
        v_ovr, sched = scale_specs[pol]
        runs.append({
            "name": f"scale055_d48_{pol}",
            "research_question": "RQ1-RQ2",
            "workload_trace": scale_trace,
            "workload_overrides": {"num_hot_docs": 48, "mean_qps": 16.0},
            "vllm_overrides": {"gpu_memory_utilization": 0.55, **v_ovr},
            "scheduler": sched,
        })

    # Part C: Multi-seed stability check (seeds 202 and 303)
    for seed in (202, 303):
        seed_trace = f"/home/xyz/CISC8003/data/traces/e4_d28_qps16_seed{seed}.jsonl"
        for pol in ("apc_fcfs", "prefsched_adaptive"):
            v_ovr, sched = specs[pol]
            runs.append({
                "name": f"seed{seed}_{pol}",
                "research_question": "RQ2",
                "workload_trace": seed_trace,
                "workload_overrides": {"seed": seed, "mean_qps": 16.0},
                "vllm_overrides": v_ovr,
                "scheduler": sched,
            })

    return {
        "suite_id": "e4_burst_scale_seeds",
        "phase": "04_main_experiments",
        "research_question": "RQ1-RQ3",
        "proxy_port": 18080,
        "workload": base_workload(mean_qps=16.0),
        "slo": {"ttft_sec": 1.5, "tpot_sec": 0.05},
        "base_vllm": base_vllm(0.38),
        "runs": runs,
    }


def main() -> None:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    suites = {
        "e1_qps_sweep.yaml": build_e1(),
        "e2_workingset_cliff.yaml": build_e2(),
        "e3_ablations.yaml": build_e3(),
        "e4_burst_scale_seeds.yaml": build_e4(),
    }
    for fname, content in suites.items():
        path = CFG_DIR / fname
        path.write_text(yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"Wrote {path} ({len(content['runs'])} runs)")


if __name__ == "__main__":
    main()
