"""PrefSched 调度状态机与 FastAPI 异步网关代理。"""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from src.prefix_tracker import (
    PrefixExtractor,
    PrefixFingerprint,
    QueuedPeerIndex,
    ShadowPrefixCache,
    serialize_messages,
)
from src.vllm_manager import fetch_vllm_metrics

PolicyName = Literal["fcfs", "sjf", "greedy_prefix", "prefsched"]


@dataclass
class SchedulerConfig:
    policy: PolicyName = "prefsched"
    max_in_flight: int | None = 10
    shadow_capacity_blocks: int = 450
    block_chars: int = 256
    min_shared_blocks: int = 3
    w_hit: float = 10.0
    w_peer: float = 4.0
    w_age: float = 2.0
    age_cap_sec: float | None = 4.0
    promotion_stride: int = 1
    use_vllm_priority: bool = True
    # KV 压力自适应准入窗口参数（仅当 adaptive_admission=True 时启用）
    adaptive_admission: bool = False
    min_in_flight: int = 8
    elastic_max_in_flight: int = 28
    kv_low_watermark: float = 0.45
    kv_high_watermark: float = 0.72


@dataclass
class QueuedItem:
    seq_id: int
    arrival_ts: float
    fingerprint: PrefixFingerprint
    payload: dict[str, Any]
    event: asyncio.Event | None = None
    dispatch_decision: dict[str, Any] = field(default_factory=dict)


class SchedulingQueue:
    """纯内存确定性调度状态机（便于与异步网关解耦和单元测试）。"""

    def __init__(self, cfg: SchedulerConfig) -> None:
        self.cfg = cfg
        self.extractor = PrefixExtractor(
            block_chars=cfg.block_chars,
            min_shared_blocks=cfg.min_shared_blocks,
        )
        self.shadow_cache = ShadowPrefixCache(
            capacity_blocks=cfg.shadow_capacity_blocks,
            min_shared_blocks=cfg.min_shared_blocks,
        )
        self.peer_index = QueuedPeerIndex(min_shared_blocks=cfg.min_shared_blocks)
        self.waiting: list[QueuedItem] = []
        self.in_flight: int = 0
        self._next_seq: int = 0

        # 运行时观测统计
        self.total_enqueued: int = 0
        self.total_dispatched: int = 0
        self.age_promotions: int = 0
        self._dispatches_since_promotion: int = 0
        self.max_queue_depth: int = 0
        self.decision_latencies_ms: list[float] = []
        self.backend_kv_usage: float = 0.0
        self.backend_waiting: int = 0

    def update_backend_pressure(self, kv_usage_perc: float, waiting_reqs: float) -> None:
        self.backend_kv_usage = max(0.0, float(kv_usage_perc))
        self.backend_waiting = max(0, int(waiting_reqs))

    def effective_max_in_flight(self) -> int | None:
        if self.cfg.policy == "fcfs":
            return None
        if not self.cfg.adaptive_admission:
            return self.cfg.max_in_flight
        if self.backend_waiting > 0 or self.backend_kv_usage >= self.cfg.kv_high_watermark:
            return self.cfg.min_in_flight
        if self.backend_kv_usage <= self.cfg.kv_low_watermark:
            return self.cfg.elastic_max_in_flight
        span = max(1e-6, self.cfg.kv_high_watermark - self.cfg.kv_low_watermark)
        ratio = (self.backend_kv_usage - self.cfg.kv_low_watermark) / span
        interp = self.cfg.elastic_max_in_flight - ratio * (
            self.cfg.elastic_max_in_flight - self.cfg.min_in_flight
        )
        return max(self.cfg.min_in_flight, int(round(interp)))

    def can_dispatch(self) -> bool:
        if not self.waiting:
            return False
        limit = self.effective_max_in_flight()
        if limit is None:
            return True
        return self.in_flight < limit

    def enqueue(self, payload: dict[str, Any], now: float, event: asyncio.Event | None = None) -> QueuedItem:
        messages = payload.get("messages")
        if isinstance(messages, list):
            text = serialize_messages(messages)
        else:
            text = str(payload.get("prompt", ""))
        fp = self.extractor.extract(text)
        item = QueuedItem(
            seq_id=self._next_seq,
            arrival_ts=now,
            fingerprint=fp,
            payload=payload,
            event=event,
        )
        self._next_seq += 1
        self.waiting.append(item)
        self.peer_index.add(fp)
        self.total_enqueued += 1
        if len(self.waiting) > self.max_queue_depth:
            self.max_queue_depth = len(self.waiting)
        return item

    def _select_index(self, now: float) -> tuple[int, int, bool, int]:
        """返回 (selected_idx, vllm_priority, promoted_by_age, shadow_hit_blocks)。"""
        policy = self.cfg.policy
        if policy == "fcfs":
            hit = self.shadow_cache.count_contiguous_hits(self.waiting[0].fingerprint)
            return 0, 1, False, hit

        if policy == "sjf":
            best_idx = min(
                range(len(self.waiting)),
                key=lambda i: (self.waiting[i].fingerprint.prompt_chars, self.waiting[i].seq_id),
            )
            hit = self.shadow_cache.count_contiguous_hits(self.waiting[best_idx].fingerprint)
            return best_idx, 1, False, hit

        # greedy_prefix 或 prefsched：若启用 age_cap_sec，按 promotion_stride 控制防饥饿晋升配额，避免过载退化为纯 FIFO
        if policy == "prefsched" and self.cfg.age_cap_sec is not None:
            urgent_indices = [
                i for i, item in enumerate(self.waiting) if (now - item.arrival_ts) >= self.cfg.age_cap_sec
            ]
            if urgent_indices and self._dispatches_since_promotion >= max(0, self.cfg.promotion_stride - 1):
                best_idx = min(urgent_indices, key=lambda i: self.waiting[i].arrival_ts)
                hit = self.shadow_cache.count_contiguous_hits(self.waiting[best_idx].fingerprint)
                return best_idx, 0, True, hit

        best_idx = 0
        best_score = float("-inf")
        best_hit = 0
        for i, item in enumerate(self.waiting):
            wait_sec = max(0.0, now - item.arrival_ts)
            hit_blocks = self.shadow_cache.count_contiguous_hits(item.fingerprint)
            peer_blocks = self.peer_index.shared_peer_blocks(item.fingerprint)
            if policy == "greedy_prefix":
                score = self.cfg.w_hit * hit_blocks + self.cfg.w_peer * peer_blocks
            else:
                score = (
                    self.cfg.w_hit * hit_blocks
                    + self.cfg.w_peer * peer_blocks
                    + self.cfg.w_age * wait_sec
                )
            # 分数相同时按 FIFO 序号打破平局
            if score > best_score or (score == best_score and item.seq_id < self.waiting[best_idx].seq_id):
                best_score = score
                best_idx = i
                best_hit = hit_blocks

        vllm_prio = 1 if (best_hit > 0 or self.peer_index.shared_peer_blocks(self.waiting[best_idx].fingerprint) > 0) else 2
        return best_idx, vllm_prio, False, best_hit

    def pop_next(self, now: float) -> QueuedItem | None:
        if not self.can_dispatch():
            return None
        t0 = time.perf_counter()
        idx, prio, promoted, hit_blocks = self._select_index(now)
        item = self.waiting.pop(idx)
        self.peer_index.remove(item.fingerprint)

        extra_blocks = max(1, (int(item.payload.get("max_tokens", 64)) + self.cfg.block_chars - 1) // self.cfg.block_chars)
        self.shadow_cache.record_dispatch(item.fingerprint, extra_decode_blocks=extra_blocks)

        self.in_flight += 1
        self.total_dispatched += 1
        if promoted:
            self.age_promotions += 1
            self._dispatches_since_promotion = 0
        else:
            self._dispatches_since_promotion += 1

        decision_ms = (time.perf_counter() - t0) * 1000.0
        self.decision_latencies_ms.append(decision_ms)
        item.dispatch_decision = {
            "priority": prio if self.cfg.use_vllm_priority else None,
            "promoted_by_age": promoted,
            "shadow_hit_blocks": hit_blocks,
            "queue_wait_ms": round(max(0.0, (now - item.arrival_ts) * 1000.0), 3),
            "decision_overhead_ms": round(decision_ms, 4),
        }
        return item

    def release_slot(self) -> None:
        if self.in_flight > 0:
            self.in_flight -= 1

    def stats(self) -> dict[str, Any]:
        lats = self.decision_latencies_ms
        mean_dec = sum(lats) / len(lats) if lats else 0.0
        max_dec = max(lats) if lats else 0.0
        return {
            "policy": self.cfg.policy,
            "max_in_flight": self.cfg.max_in_flight,
            "adaptive_admission": self.cfg.adaptive_admission,
            "effective_max_in_flight": self.effective_max_in_flight(),
            "backend_kv_usage": round(self.backend_kv_usage, 4),
            "backend_waiting": self.backend_waiting,
            "shadow_capacity_blocks": self.shadow_cache.capacity_blocks,
            "shadow_used_blocks": len(self.shadow_cache),
            "total_enqueued": self.total_enqueued,
            "total_dispatched": self.total_dispatched,
            "in_flight": self.in_flight,
            "waiting_depth": len(self.waiting),
            "max_queue_depth": self.max_queue_depth,
            "age_promotions": self.age_promotions,
            "mean_decision_overhead_ms": round(mean_dec, 4),
            "max_decision_overhead_ms": round(max_dec, 4),
        }


def create_proxy_app(backend_url: str, cfg: SchedulerConfig) -> FastAPI:
    """构建可直接前置在 vLLM 前端的 OpenAI 兼容调度代理。"""
    queue = SchedulingQueue(cfg)
    cond_lock = asyncio.Lock()

    # 清除本地代理干扰变量，确保访问 127.0.0.1 走直连
    for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        os.environ.pop(k, None)

    client = httpx.AsyncClient(
        base_url=backend_url,
        timeout=httpx.Timeout(300.0, connect=10.0),
        limits=httpx.Limits(max_connections=512, max_keepalive_connections=128),
        trust_env=False,
    )

    async def _pump_queue() -> None:
        async with cond_lock:
            now = time.perf_counter()
            while queue.can_dispatch():
                item = queue.pop_next(now)
                if item is not None and item.event is not None:
                    item.event.set()

    async def _pressure_poller(stop_ev: asyncio.Event) -> None:
        while not stop_ev.is_set():
            try:
                m = await fetch_vllm_metrics(client, backend_url)
                async with cond_lock:
                    queue.update_backend_pressure(
                        m.get("gpu_cache_usage_perc", 0.0),
                        m.get("num_requests_waiting", 0.0),
                    )
                await _pump_queue()
            except Exception:
                pass
            try:
                await asyncio.wait_for(stop_ev.wait(), timeout=0.2)
            except TimeoutError:
                pass

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop_ev = asyncio.Event()
        poller_task = asyncio.create_task(_pressure_poller(stop_ev)) if cfg.adaptive_admission else None
        try:
            yield
        finally:
            stop_ev.set()
            if poller_task is not None:
                await poller_task
            await client.aclose()

    app = FastAPI(title="PrefSched Gateway", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "policy": cfg.policy, "in_flight": queue.in_flight}

    @app.get("/proxy_stats")
    async def proxy_stats() -> dict[str, Any]:
        return queue.stats()

    @app.post("/proxy_reset")
    async def proxy_reset() -> dict[str, Any]:
        async with cond_lock:
            queue.shadow_cache.clear()
            queue.total_enqueued = 0
            queue.total_dispatched = 0
            queue.age_promotions = 0
            queue._dispatches_since_promotion = 0
            queue.max_queue_depth = 0
            queue.decision_latencies_ms.clear()
        return {"status": "reset"}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        payload = await request.json()
        event = asyncio.Event()
        async with cond_lock:
            item = queue.enqueue(payload, time.perf_counter(), event=event)
        await _pump_queue()
        await event.wait()

        forward_payload = dict(item.payload)
        decision = item.dispatch_decision
        if decision.get("priority") is not None:
            forward_payload["priority"] = decision["priority"]

        headers = {
            "x-prefsched-policy": cfg.policy,
            "x-prefsched-queue-ms": str(decision.get("queue_wait_ms", 0.0)),
            "x-prefsched-priority": str(decision.get("priority", "")),
            "x-prefsched-promoted": str(decision.get("promoted_by_age", False)).lower(),
            "x-prefsched-hit-blocks": str(decision.get("shadow_hit_blocks", 0)),
            "x-prefsched-decision-ms": str(decision.get("decision_overhead_ms", 0.0)),
        }

        is_stream = bool(forward_payload.get("stream", False))
        if not is_stream:
            try:
                resp = await client.post("/v1/chat/completions", json=forward_payload)
                return Response(
                    content=resp.content,
                    status_code=resp.status_code,
                    media_type="application/json",
                    headers=headers,
                )
            finally:
                async with cond_lock:
                    queue.release_slot()
                await _pump_queue()

        # 流式透传：保持与客户端完整 SSE 对齐，流结束后再释放槽位
        req = client.build_request("POST", "/v1/chat/completions", json=forward_payload)
        upstream_resp = await client.send(req, stream=True)
        if upstream_resp.status_code != 200:
            err_body = await upstream_resp.aread()
            await upstream_resp.aclose()
            async with cond_lock:
                queue.release_slot()
            await _pump_queue()
            return JSONResponse(status_code=upstream_resp.status_code, content={"error": err_body.decode("utf-8", errors="replace")})

        async def _stream_gen():
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    yield chunk
            finally:
                await upstream_resp.aclose()
                async with cond_lock:
                    queue.release_slot()
                await _pump_queue()

        return StreamingResponse(
            _stream_gen(),
            media_type="text/event-stream",
            headers=headers,
        )

    return app
