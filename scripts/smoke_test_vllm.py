"""Phase 1 vLLM V1 离线/在线冒烟测试脚本：验证 sm_120、Gemma-3 Hybrid APC、Priority 调度与 /metrics 指标。"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ["HF_HOME"] = "/home/xyz/.cache/huggingface"
os.environ["HF_HUB_CACHE"] = "/home/xyz/.cache/huggingface/hub"
os.environ["HF_DATASETS_CACHE"] = "/home/xyz/.cache/huggingface/datasets"


def parse_metric_sum(metrics_text: str, metric_name: str) -> float:
    total = 0.0
    for line in metrics_text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if re.match(rf"^{re.escape(metric_name)}(\{{[^}}]*\}})?\s+", line):
            val = float(line.split()[-1])
            total += val
    return total


def wait_for_server(base_url: str, proc: subprocess.Popen, timeout_sec: int = 180) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"vLLM server exited early with code {rc}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(2)
    raise TimeoutError(f"vLLM server did not become ready within {timeout_sec}s")


def send_chat(base_url: str, model: str, prompt: str, priority: int = 0) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 32,
        "temperature": 0.0,
        "priority": priority,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    return {"elapsed_sec": round(elapsed, 4), "usage": body.get("usage", {}), "text": body["choices"][0]["message"]["content"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attention-backend", default="TRITON_ATTN", help="vLLM attention backend (TRITON_ATTN verified on 570.195.03+sm_120)")
    parser.add_argument("--model", default="google/gemma-3-4b-it")
    parser.add_argument("--port", type=int, default=18000)
    args = parser.parse_args()

    port = args.port
    base_url = f"http://127.0.0.1:{port}"
    model = args.model
    env = os.environ.copy()
    env["HF_HOME"] = "/home/xyz/.cache/huggingface"
    env["HF_HUB_CACHE"] = "/home/xyz/.cache/huggingface/hub"
    env["HF_DATASETS_CACHE"] = "/home/xyz/.cache/huggingface/datasets"
    env["HF_HUB_OFFLINE"] = "1"
    env["VLLM_ATTENTION_BACKEND"] = args.attention_backend
    # 确保本地请求不经 socks 代理
    for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        env.pop(k, None)

    vllm_bin = str(Path(sys.executable).parent / "vllm")
    cmd = [
        vllm_bin,
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "2048",
        "--gpu-memory-utilization",
        "0.5",
        "--mm-encoder-attn-backend",
        "TORCH_SDPA",
        "--limit-mm-per-prompt",
        '{"image": 0}',
        "--enable-prefix-caching",
        "--scheduling-policy",
        "priority",
    ]
    log_path = Path("/home/xyz/CISC8003/results/phase1_vllm_smoke.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8")

    print(f"[INFO] Starting vLLM server: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    try:
        wait_for_server(base_url, proc, timeout_sec=180)
        print("[OK] vLLM server is healthy!")

        shared_prefix = (
            "Context: " + " ".join(["Cloud and distributed systems manage KV caches efficiently across concurrent requests."] * 40)
        )
        r1 = send_chat(base_url, model, shared_prefix + "\nQuestion: Summarize the context in 10 words.", priority=2)
        r2 = send_chat(base_url, model, shared_prefix + "\nQuestion: What does the context say about KV caches?", priority=1)

        with urllib.request.urlopen(f"{base_url}/metrics", timeout=5) as resp:
            metrics_text = resp.read().decode("utf-8")

        hits = parse_metric_sum(metrics_text, "vllm:prefix_cache_hits_total") or parse_metric_sum(metrics_text, "vllm:prefix_cache_hits")
        queries = parse_metric_sum(metrics_text, "vllm:prefix_cache_queries_total") or parse_metric_sum(metrics_text, "vllm:prefix_cache_queries")
        matched_metric_lines = [
            line for line in metrics_text.splitlines()
            if ("prefix_cache" in line or "gpu_cache_usage" in line) and not line.startswith("#")
        ]

        summary = {
            "model": model,
            "scheduling_policy": "priority",
            "enable_prefix_caching": True,
            "cold_request": r1,
            "warm_request": r2,
            "prefix_cache_hits": hits,
            "prefix_cache_queries": queries,
            "hit_rate_observed": round(hits / queries, 4) if queries > 0 else 0.0,
            "sample_metric_lines": matched_metric_lines[:15],
        }
        out_path = Path("/home/xyz/CISC8003/results/phase1_vllm_smoke.json")
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()


if __name__ == "__main__":
    main()
