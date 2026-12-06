"""端到端基准测试运行器：拉起隔离 vLLM + PrefSched 网关，流式回放 Trace 并生成可追溯产物。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.metrics import RequestRecord, summarize_results
from src.scheduler import SchedulerConfig, create_proxy_app
from src.vllm_manager import VLLMServer, VLLMServerConfig, fetch_vllm_metrics
from src.workload import WorkloadConfig, WorkloadRequest, generate_workload, load_workload, save_workload


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", "/home/xyz/CISC8003", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.call(
            ["git", "-C", "/home/xyz/CISC8003", "diff", "--quiet"],
            stderr=subprocess.DEVNULL,
        )
        return f"{out}-dirty" if dirty != 0 else out
    except Exception:
        return "uncommitted"


class ProxyThreadServer:
    """在独立线程的事件循环中运行 FastAPI 网关，避免阻塞主压测协程。"""

    def __init__(self, backend_url: str, cfg: SchedulerConfig, host: str = "127.0.0.1", port: int = 18080) -> None:
        self.app = create_proxy_app(backend_url, cfg)
        self.host = host
        self.port = port
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, timeout_sec: float = 15.0) -> None:
        uv_cfg = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(uv_cfg)

        def _run() -> None:
            assert self._server is not None
            self._server.run()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

        deadline = time.time() + timeout_sec
        with httpx.Client(trust_env=False, timeout=1.0) as c:
            while time.time() < deadline:
                try:
                    if c.get(f"{self.base_url}/health").status_code == 200:
                        return
                except Exception:
                    pass
                time.sleep(0.1)
        raise TimeoutError("PrefSched proxy did not start in time")

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)


async def _send_streaming_request(
    client: httpx.AsyncClient,
    proxy_url: str,
    model: str,
    req: WorkloadRequest,
    t0: float,
) -> RequestRecord:
    delay = req.arrival_offset_sec - (time.perf_counter() - t0)
    if delay > 0:
        await asyncio.sleep(delay)

    actual_send = time.perf_counter() - t0
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": req.prompt}],
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    first_token_ts: float | None = None
    prompt_tokens = 0
    completion_tokens = 0
    status_code = 0
    error: str | None = None
    queue_wait_ms = 0.0
    prio_assigned: int | None = None
    promoted = False
    hit_blocks = 0
    decision_ms = 0.0

    send_wall = time.perf_counter()
    try:
        async with client.stream("POST", f"{proxy_url}/v1/chat/completions", json=payload) as resp:
            status_code = resp.status_code
            queue_wait_ms = float(resp.headers.get("x-prefsched-queue-ms", "0") or 0.0)
            p_raw = resp.headers.get("x-prefsched-priority", "")
            prio_assigned = int(p_raw) if p_raw.strip().lstrip("-").isdigit() else None
            promoted = resp.headers.get("x-prefsched-promoted", "false").lower() == "true"
            hit_blocks = int(resp.headers.get("x-prefsched-hit-blocks", "0") or 0)
            decision_ms = float(resp.headers.get("x-prefsched-decision-ms", "0") or 0.0)

            if status_code != 200:
                body = await resp.aread()
                error = body.decode("utf-8", errors="replace")[:300]
            else:
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    if chunk.get("usage"):
                        prompt_tokens = int(chunk["usage"].get("prompt_tokens", 0))
                        completion_tokens = int(chunk["usage"].get("completion_tokens", 0))
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        if (delta.get("content") or delta.get("reasoning_content")) and first_token_ts is None:
                            first_token_ts = time.perf_counter()
    except Exception as exc:
        error = repr(exc)

    end_wall = time.perf_counter()
    e2e = end_wall - send_wall
    ttft = (first_token_ts - send_wall) if first_token_ts is not None else None
    queue_wait_sec = queue_wait_ms / 1000.0
    server_ttft = max(0.0, ttft - queue_wait_sec) if ttft is not None else None
    tpot = (
        (end_wall - first_token_ts) / max(1, completion_tokens - 1)
        if (first_token_ts is not None and completion_tokens > 1)
        else None
    )

    return RequestRecord(
        req_id=req.req_id,
        request_kind=req.request_kind,
        prefix_group_id=req.prefix_group_id,
        arrival_offset_sec=req.arrival_offset_sec,
        actual_send_offset_sec=round(actual_send, 5),
        first_token_offset_sec=round(first_token_ts - t0, 5) if first_token_ts is not None else None,
        end_offset_sec=round(end_wall - t0, 5),
        ttft_sec=round(ttft, 5) if ttft is not None else None,
        queue_wait_sec=round(queue_wait_sec, 5),
        server_ttft_sec=round(server_ttft, 5) if server_ttft is not None else None,
        e2e_sec=round(e2e, 5),
        tpot_sec=round(tpot, 5) if tpot is not None else None,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        priority_assigned=prio_assigned,
        promoted_by_age=promoted,
        shadow_hit_blocks=hit_blocks,
        decision_overhead_ms=decision_ms,
        status_code=status_code,
        error=error,
    )


async def _run_replay(
    requests: list[WorkloadRequest],
    vllm_url: str,
    proxy_url: str,
    model: str,
) -> tuple[list[RequestRecord], float, dict[str, float], dict[str, float], list[dict[str, float]], dict[str, Any]]:
    metric_samples: list[dict[str, float]] = []
    stop_event = asyncio.Event()

    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(300.0, connect=10.0), limits=httpx.Limits(max_connections=512)) as client:
        # 1. 预热 1 条短请求触发模型/JIT 完成就绪，确保基准窗口干净，再重置代理影子缓存
        # 注：若启用了前缀缓存，用极短无关文本预热，避免污染实验前缀
        await client.post(
            f"{proxy_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 2,
                "temperature": 0.0,
            },
        )
        await client.post(f"{proxy_url}/proxy_reset")

        metrics_before = await fetch_vllm_metrics(client, vllm_url)

        async def _sampler() -> None:
            while not stop_event.is_set():
                try:
                    m = await fetch_vllm_metrics(client, vllm_url)
                    metric_samples.append(m)
                except Exception:
                    pass
                await asyncio.sleep(0.5)

        sampler_task = asyncio.create_task(_sampler())
        t0 = time.perf_counter()
        tasks = [
            asyncio.create_task(_send_streaming_request(client, proxy_url, model, req, t0))
            for req in requests
        ]
        records = await asyncio.gather(*tasks)
        total_wall = time.perf_counter() - t0
        stop_event.set()
        await sampler_task

        metrics_after = await fetch_vllm_metrics(client, vllm_url)
        proxy_stats = (await client.get(f"{proxy_url}/proxy_stats")).json()
        return list(records), total_wall, metrics_before, metrics_after, metric_samples, proxy_stats


def run_single_experiment(
    exp_id: str,
    phase: str,
    research_question: str,
    workload_trace_path: Path,
    vllm_cfg: VLLMServerConfig,
    sched_cfg: SchedulerConfig,
    slo_ttft_sec: float = 1.5,
    slo_tpot_sec: float = 0.05,
    proxy_port: int = 18080,
) -> dict[str, Any]:
    """运行单次完全冷启动隔离的端到端基准实验，并写入完整 TRACEABILITY 产物。"""
    import torch
    import vllm

    for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        os.environ.pop(k, None)

    out_dir = Path("/home/xyz/CISC8003/results") / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    requests = load_workload(workload_trace_path)

    server = VLLMServer(vllm_cfg, log_path=out_dir / "vllm_server.log")
    proxy: ProxyThreadServer | None = None
    try:
        server.start(timeout_sec=240)
        proxy = ProxyThreadServer(server.base_url, sched_cfg, port=proxy_port)
        proxy.start()

        records, total_wall, m_before, m_after, m_samples, p_stats = asyncio.run(
            _run_replay(requests, server.base_url, proxy.base_url, vllm_cfg.model)
        )
    finally:
        if proxy is not None:
            proxy.stop()
        server.stop()

    summary = summarize_results(
        records=records,
        total_wall_sec=total_wall,
        metrics_before=m_before,
        metrics_after=m_after,
        metric_samples=m_samples,
        proxy_stats=p_stats,
        slo_ttft_sec=slo_ttft_sec,
        slo_tpot_sec=slo_tpot_sec,
    )
    summary["vllm_kv_capacity"] = {
        "kv_cache_gib": server.kv_cache_gib,
        "kv_cache_tokens": server.kv_cache_tokens,
    }

    manifest = {
        "exp_id": exp_id,
        "phase": phase,
        "research_question": research_question,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": _git_commit(),
        "command": " ".join(sys.argv),
        "hardware": {
            "vram_preflight": server.vram_preflight,
            "platform": platform.platform(),
        },
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "vllm": vllm.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "vllm_config": asdict(vllm_cfg),
        "scheduler_config": asdict(sched_cfg),
        "workload_trace": str(workload_trace_path),
        "budget_and_cost": {
            "wall_clock_sec": round(total_wall, 3),
            "total_prompt_tokens": summary["total_prompt_tokens"],
            "total_completion_tokens": summary["total_completion_tokens"],
        },
        "status": "completed",
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    with (out_dir / "raw_records.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

    note = (
        f"# {exp_id}\n\n"
        f"- Policy: `{sched_cfg.policy}`, APC: `{vllm_cfg.enable_prefix_caching}`, "
        f"max_in_flight: `{sched_cfg.max_in_flight}`, age_cap_sec: `{sched_cfg.age_cap_sec}`\n"
        f"- Throughput: `{summary['throughput_req_s']} req/s`, Goodput: `{summary['slo_goodput_req_s']} req/s`\n"
        f"- TTFT (P50 / P95 / P99): `{summary['overall']['ttft_sec']['p50']}s / "
        f"{summary['overall']['ttft_sec']['p95']}s / {summary['overall']['ttft_sec']['p99']}s`\n"
        f"- Cold TTFT P99: `{summary['cold_chat']['ttft_sec']['p99']}s`, "
        f"Prefix Hit Rate: `{summary['engine_kv_metrics']['prefix_cache_hit_rate']}`\n"
    )
    (out_dir / "notes.md").write_text(note, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a PrefSched benchmark config")
    parser.add_argument("--config", required=True, help="YAML config path")
    args = parser.parse_args()

    cfg_raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    trace_path = Path(cfg_raw["workload_trace"])
    if not trace_path.exists():
        w_cfg = WorkloadConfig(**cfg_raw["workload"])
        reqs = generate_workload(w_cfg)
        save_workload(reqs, trace_path)

    vllm_cfg = VLLMServerConfig(**cfg_raw["vllm"])
    sched_cfg = SchedulerConfig(**cfg_raw["scheduler"])
    slo_cfg = cfg_raw.get("slo", {})

    summary = run_single_experiment(
        exp_id=cfg_raw["exp_id"],
        phase=cfg_raw.get("phase", "03_pilot_and_calibration"),
        research_question=cfg_raw.get("research_question", "RQ1"),
        workload_trace_path=trace_path,
        vllm_cfg=vllm_cfg,
        sched_cfg=sched_cfg,
        slo_ttft_sec=float(slo_cfg.get("ttft_sec", 1.5)),
        slo_tpot_sec=float(slo_cfg.get("tpot_sec", 0.05)),
        proxy_port=int(cfg_raw.get("proxy_port", 18080)),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
