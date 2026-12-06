"""vLLM V1 服务生命周期管理、RTX 5090 显存预检与 Prometheus /metrics 采集。"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


def query_gpu_vram() -> dict[str, Any]:
    """查询当前 RTX 5090 总显存与空闲显存（MiB），避免与桌面应用冲突。"""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    first_line = out.splitlines()[0]
    name, total_s, used_s, free_s = [x.strip() for x in first_line.split(",")]
    return {
        "gpu_name": name,
        "total_mib": int(total_s),
        "used_mib": int(used_s),
        "free_mib": int(free_s),
    }


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """从 vLLM /metrics 文本中解析关键前缀缓存与 KV 使用率指标。"""
    wanted = {
        "prefix_cache_queries": ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries"),
        "prefix_cache_hits": ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"),
        "gpu_cache_usage_perc": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
        "num_requests_running": ("vllm:num_requests_running",),
        "num_requests_waiting": ("vllm:num_requests_waiting",),
    }
    sums: dict[str, float] = {k: 0.0 for k in wanted}
    seen: dict[str, bool] = {k: False for k in wanted}

    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        for key, aliases in wanted.items():
            for alias in aliases:
                if re.match(rf"^{re.escape(alias)}(\{{[^}}]*\}})?\s+", line):
                    val = float(line.split()[-1])
                    sums[key] += val
                    seen[key] = True
                    break
    return {k: (sums[k] if seen[k] else 0.0) for k in wanted}


async def fetch_vllm_metrics(client: httpx.AsyncClient, base_url: str) -> dict[str, float]:
    resp = await client.get(f"{base_url}/metrics", timeout=5.0)
    resp.raise_for_status()
    return parse_prometheus_metrics(resp.text)


@dataclass
class VLLMServerConfig:
    model: str = "google/gemma-3-4b-it"
    host: str = "127.0.0.1"
    port: int = 18001
    dtype: str = "bfloat16"
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.50
    max_num_seqs: int = 64
    enable_prefix_caching: bool = True
    scheduling_policy: str = "priority"
    attention_backend: str = "TRITON_ATTN"
    is_multimodal_vlm: bool = True


class VLLMServer:
    """确保每次对比实验都在全新冷 KV Cache 状态下拉起 vLLM 并在结束后干净退出。"""

    def __init__(self, cfg: VLLMServerConfig, log_path: Path) -> None:
        self.cfg = cfg
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self._log_file = None
        self.kv_cache_tokens: int | None = None
        self.kv_cache_gib: float | None = None
        self.vram_preflight: dict[str, Any] = {}

    @property
    def base_url(self) -> str:
        return f"http://{self.cfg.host}:{self.cfg.port}"

    def start(self, timeout_sec: int = 240) -> None:
        vram = query_gpu_vram()
        self.vram_preflight = vram
        needed_mib = vram["total_mib"] * self.cfg.gpu_memory_utilization
        if needed_mib > vram["free_mib"] - 256:
            raise RuntimeError(
                f"Insufficient free VRAM: requested {needed_mib:.0f} MiB "
                f"(util={self.cfg.gpu_memory_utilization}), but only {vram['free_mib']} MiB free "
                f"({vram['used_mib']} MiB currently used by desktop/other processes)."
            )

        env = os.environ.copy()
        env["HF_HOME"] = "/home/xyz/.cache/huggingface"
        env["HF_HUB_CACHE"] = "/home/xyz/.cache/huggingface/hub"
        env["HF_DATASETS_CACHE"] = "/home/xyz/.cache/huggingface/datasets"
        env["HF_HUB_OFFLINE"] = "1"
        env["VLLM_ATTENTION_BACKEND"] = self.cfg.attention_backend
        for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
            env.pop(k, None)

        vllm_bin = str(Path(sys.executable).parent / "vllm")
        cmd = [
            vllm_bin,
            "serve",
            self.cfg.model,
            "--host",
            self.cfg.host,
            "--port",
            str(self.cfg.port),
            "--dtype",
            self.cfg.dtype,
            "--max-model-len",
            str(self.cfg.max_model_len),
            "--gpu-memory-utilization",
            str(self.cfg.gpu_memory_utilization),
            "--max-num-seqs",
            str(self.cfg.max_num_seqs),
            "--scheduling-policy",
            self.cfg.scheduling_policy,
            "--disable-log-requests",
        ]
        if self.cfg.enable_prefix_caching:
            cmd.append("--enable-prefix-caching")
        else:
            cmd.append("--no-enable-prefix-caching")

        if self.cfg.is_multimodal_vlm:
            cmd.extend([
                "--mm-encoder-attn-backend",
                "TORCH_SDPA",
                "--limit-mm-per-prompt",
                '{"image": 0}',
            ])

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self._log_file, stderr=subprocess.STDOUT, env=env)

        deadline = time.time() + timeout_sec
        with httpx.Client(trust_env=False, timeout=2.0) as client:
            while time.time() < deadline:
                rc = self.proc.poll()
                if rc is not None:
                    raise RuntimeError(f"vLLM exited early with code {rc}; check {self.log_path}")
                try:
                    resp = client.get(f"{self.base_url}/health")
                    if resp.status_code == 200:
                        self._parse_startup_kv_info()
                        return
                except Exception:
                    pass
                time.sleep(2.0)
        raise TimeoutError(f"vLLM did not become healthy within {timeout_sec}s")

    def _parse_startup_kv_info(self) -> None:
        if not self.log_path.exists():
            return
        text = self.log_path.read_text(encoding="utf-8", errors="replace")
        m_gib = re.search(r"Available KV cache memory:\s*([0-9.]+)\s*GiB", text)
        if m_gib:
            self.kv_cache_gib = float(m_gib.group(1))
        m_tok = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", text)
        if m_tok:
            self.kv_cache_tokens = int(m_tok.group(1).replace(",", ""))

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
