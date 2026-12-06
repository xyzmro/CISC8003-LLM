"""流式实验指标统计、分位计算、SLO Goodput 与公平性（Jain's Index）汇总。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class RequestRecord:
    req_id: str
    request_kind: str
    prefix_group_id: str
    arrival_offset_sec: float
    actual_send_offset_sec: float
    first_token_offset_sec: float | None
    end_offset_sec: float
    ttft_sec: float | None
    queue_wait_sec: float
    server_ttft_sec: float | None
    e2e_sec: float
    tpot_sec: float | None
    prompt_tokens: int
    completion_tokens: int
    priority_assigned: int | None
    promoted_by_age: bool
    shadow_hit_blocks: int
    decision_overhead_ms: float
    status_code: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (q / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(s[lo], 5)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 5)


def dist_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 5),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": round(max(values), 5),
    }


def jains_fairness_index(values: list[float]) -> float:
    """Jain's Fairness Index: (sum x_i)^2 / (n * sum x_i^2)，越接近 1.0 越公平。"""
    pos = [v for v in values if v > 0]
    if not pos:
        return 1.0
    s = sum(pos)
    sq = sum(v * v for v in pos)
    return round((s * s) / (len(pos) * sq), 5)


def summarize_results(
    records: list[RequestRecord],
    total_wall_sec: float,
    metrics_before: dict[str, float],
    metrics_after: dict[str, float],
    metric_samples: list[dict[str, float]],
    proxy_stats: dict[str, Any],
    slo_ttft_sec: float = 1.5,
    slo_tpot_sec: float = 0.05,
) -> dict[str, Any]:
    ok = [r for r in records if r.status_code == 200 and r.ttft_sec is not None]
    failed = [r for r in records if r.status_code != 200 or r.ttft_sec is None]

    def _subset_summary(sub: list[RequestRecord]) -> dict[str, Any]:
        ttfts = [r.ttft_sec for r in sub if r.ttft_sec is not None]
        q_waits = [r.queue_wait_sec for r in sub]
        srv_ttfts = [r.server_ttft_sec for r in sub if r.server_ttft_sec is not None]
        tpots = [r.tpot_sec for r in sub if r.tpot_sec is not None]
        e2es = [r.e2e_sec for r in sub]
        slo_ok = [
            r
            for r in sub
            if r.ttft_sec is not None
            and r.ttft_sec <= slo_ttft_sec
            and (r.tpot_sec is None or r.tpot_sec <= slo_tpot_sec)
        ]
        return {
            "count": len(sub),
            "ttft_sec": dist_stats(ttfts),
            "queue_wait_sec": dist_stats(q_waits),
            "server_ttft_sec": dist_stats(srv_ttfts),
            "tpot_sec": dist_stats(tpots),
            "e2e_sec": dist_stats(e2es),
            "slo_pass_rate": round(len(slo_ok) / len(sub), 4) if sub else 0.0,
        }

    rag_sub = [r for r in ok if r.request_kind == "rag_shared"]
    cold_sub = [r for r in ok if r.request_kind == "cold_chat"]

    slo_ok_all = [
        r
        for r in ok
        if r.ttft_sec is not None
        and r.ttft_sec <= slo_ttft_sec
        and (r.tpot_sec is None or r.tpot_sec <= slo_tpot_sec)
    ]

    total_prompt_tokens = sum(r.prompt_tokens for r in ok)
    total_completion_tokens = sum(r.completion_tokens for r in ok)

    delta_queries = max(
        0.0,
        metrics_after.get("prefix_cache_queries", 0.0) - metrics_before.get("prefix_cache_queries", 0.0),
    )
    delta_hits = max(
        0.0,
        metrics_after.get("prefix_cache_hits", 0.0) - metrics_before.get("prefix_cache_hits", 0.0),
    )

    gpu_usages = [s.get("gpu_cache_usage_perc", 0.0) for s in metric_samples]
    waiting_reqs = [s.get("num_requests_waiting", 0.0) for s in metric_samples]

    rag_ttft_mean = (
        sum(r.ttft_sec for r in rag_sub if r.ttft_sec is not None) / len(rag_sub) if rag_sub else 0.0
    )
    cold_ttft_mean = (
        sum(r.ttft_sec for r in cold_sub if r.ttft_sec is not None) / len(cold_sub) if cold_sub else 0.0
    )

    return {
        "total_requests": len(records),
        "succeeded": len(ok),
        "failed": len(failed),
        "total_wall_sec": round(total_wall_sec, 4),
        "throughput_req_s": round(len(ok) / total_wall_sec, 4) if total_wall_sec > 0 else 0.0,
        "output_tok_s": round(total_completion_tokens / total_wall_sec, 2) if total_wall_sec > 0 else 0.0,
        "total_tok_s": round((total_prompt_tokens + total_completion_tokens) / total_wall_sec, 2)
        if total_wall_sec > 0
        else 0.0,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "slo_targets": {"ttft_sec": slo_ttft_sec, "tpot_sec": slo_tpot_sec},
        "slo_goodput_req_s": round(len(slo_ok_all) / total_wall_sec, 4) if total_wall_sec > 0 else 0.0,
        "overall": _subset_summary(ok),
        "rag_shared": _subset_summary(rag_sub),
        "cold_chat": _subset_summary(cold_sub),
        "fairness": {
            "jains_ttft_all": jains_fairness_index([r.ttft_sec for r in ok if r.ttft_sec is not None]),
            "jains_rag_vs_cold_mean_ttft": jains_fairness_index([rag_ttft_mean, cold_ttft_mean])
            if (rag_sub and cold_sub)
            else 1.0,
            "cold_to_rag_ttft_ratio": round(cold_ttft_mean / rag_ttft_mean, 4)
            if rag_ttft_mean > 0 and cold_sub
            else None,
        },
        "engine_kv_metrics": {
            "delta_prefix_cache_queries": delta_queries,
            "delta_prefix_cache_hits": delta_hits,
            "prefix_cache_hit_rate": round(delta_hits / delta_queries, 4) if delta_queries > 0 else 0.0,
            "gpu_kv_usage_mean": round(sum(gpu_usages) / len(gpu_usages), 4) if gpu_usages else 0.0,
            "gpu_kv_usage_peak": round(max(gpu_usages), 4) if gpu_usages else 0.0,
            "vllm_waiting_peak": max(waiting_reqs) if waiting_reqs else 0.0,
        },
        "gateway_stats": proxy_stats,
    }
