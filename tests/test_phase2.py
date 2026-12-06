"""Phase 2 核心组件单元测试：负载生成器、前缀块哈希/影子 LRU、调度策略与流式代理。"""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
import httpx

sys.path.insert(0, "/home/xyz/CISC8003")

from src.metrics import RequestRecord, jains_fairness_index, summarize_results
from src.prefix_tracker import PrefixExtractor, QueuedPeerIndex, ShadowPrefixCache, serialize_messages
from src.scheduler import SchedulerConfig, SchedulingQueue, create_proxy_app
from src.vllm_manager import parse_prometheus_metrics
from src.workload import WorkloadConfig, generate_workload, summarize_workload


class TestWorkload(unittest.TestCase):
    def test_determinism_and_burstiness(self) -> None:
        cfg_p = WorkloadConfig(num_requests=60, num_hot_docs=12, arrival_mode="poisson", mean_qps=4.0, seed=7)
        cfg_b = WorkloadConfig(num_requests=60, num_hot_docs=12, arrival_mode="burstgpt", mean_qps=4.0, seed=7)
        r1 = generate_workload(cfg_p)
        r2 = generate_workload(cfg_p)
        self.assertEqual(r1, r2)

        rb = generate_workload(cfg_b)
        sp = summarize_workload(r1)
        sb = summarize_workload(rb)
        self.assertEqual(sp["total_requests"], 60)
        self.assertEqual(sb["total_requests"], 60)
        self.assertGreater(sb["interarrival_cv"], sp["interarrival_cv"])


class TestPrefixAndScheduler(unittest.TestCase):
    def test_prefix_chain_and_shadow_lru(self) -> None:
        ext = PrefixExtractor(block_chars=128, min_shared_blocks=3, max_prefix_blocks=20)
        shared = "Document A technical content " * 40
        fp1 = ext.extract(shared + "\nQuestion 1")
        fp2 = ext.extract(shared + "\nQuestion 2")
        fp_cold = ext.extract("Totally unrelated short user query " * 20)

        self.assertGreaterEqual(fp1.num_blocks, 8)
        self.assertEqual(fp1.block_hashes[:8], fp2.block_hashes[:8])
        self.assertNotEqual(fp1.block_hashes[0], fp_cold.block_hashes[0])

        cache = ShadowPrefixCache(capacity_blocks=20, min_shared_blocks=3)
        self.assertEqual(cache.count_contiguous_hits(fp1), 0)
        cache.record_dispatch(fp1, extra_decode_blocks=1)
        self.assertGreaterEqual(cache.count_contiguous_hits(fp2), 8)
        self.assertEqual(cache.count_contiguous_hits(fp_cold), 0)

        # 触发容量驱逐
        for i in range(6):
            cold_i = ext.extract(f"Unique cold prompt {i} " * 40)
            cache.record_dispatch(cold_i, extra_decode_blocks=2)
        self.assertLessEqual(len(cache), 20)
        self.assertEqual(cache.count_contiguous_hits(fp2), 0)

    def test_queued_peer_index(self) -> None:
        ext = PrefixExtractor(block_chars=128, min_shared_blocks=3)
        idx = QueuedPeerIndex(min_shared_blocks=3)
        shared = "Shared context block " * 40
        fp1 = ext.extract(shared + "Q1")
        fp2 = ext.extract(shared + "Q2")
        fp3 = ext.extract("Independent cold text " * 40)
        idx.add(fp1)
        idx.add(fp2)
        idx.add(fp3)
        self.assertGreater(idx.shared_peer_blocks(fp1), 0)
        self.assertEqual(idx.shared_peer_blocks(fp3), 0)
        idx.remove(fp2)
        self.assertEqual(idx.shared_peer_blocks(fp1), 0)

    def test_greedy_starves_while_prefsched_promotes(self) -> None:
        doc_a = "DocA shared technical specification " * 60
        cold_text = "Cold single user prompt " * 20

        def make_payload(text: str) -> dict:
            return {"messages": [{"role": "user", "content": text}], "max_tokens": 32}

        # 1. 验证 greedy_prefix 持续选择热前缀，饿死冷请求
        greedy_q = SchedulingQueue(
            SchedulerConfig(policy="greedy_prefix", max_in_flight=2, age_cap_sec=None)
        )
        greedy_q.enqueue(make_payload(doc_a + "q0"), now=0.0)
        greedy_q.pop_next(now=0.0)  # 预热 doc_a 进入影子缓存
        greedy_q.release_slot()

        greedy_q.enqueue(make_payload(cold_text), now=1.0)
        greedy_q.enqueue(make_payload(doc_a + "q1"), now=1.1)
        greedy_q.enqueue(make_payload(doc_a + "q2"), now=1.2)
        first = greedy_q.pop_next(now=10.0)
        self.assertIsNotNone(first)
        self.assertIn("DocA", serialize_messages(first.payload["messages"]))
        self.assertFalse(first.dispatch_decision["promoted_by_age"])

        # 2. 验证 prefsched 在达到 age_cap_sec=4.0 后立刻晋升冷请求并赋予 priority=0
        pref_q = SchedulingQueue(
            SchedulerConfig(policy="prefsched", max_in_flight=2, age_cap_sec=4.0)
        )
        pref_q.enqueue(make_payload(doc_a + "q0"), now=0.0)
        pref_q.pop_next(now=0.0)
        pref_q.release_slot()

        pref_q.enqueue(make_payload(cold_text), now=1.0)
        pref_q.enqueue(make_payload(doc_a + "q1"), now=1.1)
        pref_q.enqueue(make_payload(doc_a + "q2"), now=1.2)

        # t=2.0 (< 4s 等待): 优先派发热前缀请求 q1
        pick1 = pref_q.pop_next(now=2.0)
        self.assertIn("q1", serialize_messages(pick1.payload["messages"]))
        self.assertEqual(pick1.dispatch_decision["priority"], 1)
        self.assertFalse(pick1.dispatch_decision["promoted_by_age"])
        pref_q.release_slot()

        # t=5.5 (cold_text 已等待 4.5s >= 4.0s): 强制晋升冷请求，priority=0
        pick2 = pref_q.pop_next(now=5.5)
        self.assertIn("Cold single", serialize_messages(pick2.payload["messages"]))
        self.assertEqual(pick2.dispatch_decision["priority"], 0)
        self.assertTrue(pick2.dispatch_decision["promoted_by_age"])

    def test_sjf_policy(self) -> None:
        sjf_q = SchedulingQueue(SchedulerConfig(policy="sjf", max_in_flight=4))
        sjf_q.enqueue({"messages": [{"role": "user", "content": "L" * 2000}]}, now=0.0)
        sjf_q.enqueue({"messages": [{"role": "user", "content": "S" * 100}]}, now=0.1)
        picked = sjf_q.pop_next(now=0.2)
        self.assertEqual(picked.fingerprint.prompt_chars, len("<|user|>\n") + 100)

    def test_adaptive_admission_window(self) -> None:
        q = SchedulingQueue(
            SchedulerConfig(
                policy="prefsched",
                adaptive_admission=True,
                min_in_flight=6,
                elastic_max_in_flight=16,
                kv_low_watermark=0.40,
                kv_high_watermark=0.65,
            )
        )
        q.update_backend_pressure(0.20, 0)
        self.assertEqual(q.effective_max_in_flight(), 16)
        q.update_backend_pressure(0.525, 0)
        self.assertEqual(q.effective_max_in_flight(), 11)
        q.update_backend_pressure(0.75, 0)
        self.assertEqual(q.effective_max_in_flight(), 6)
        q.update_backend_pressure(0.20, 2)
        self.assertEqual(q.effective_max_in_flight(), 6)

    def test_promotion_stride_prevents_fifo_collapse(self) -> None:
        doc_a = "DocA shared technical specification " * 60
        cold_text = "Cold single user prompt " * 20

        def make_payload(text: str) -> dict:
            return {"messages": [{"role": "user", "content": text}], "max_tokens": 32}

        q = SchedulingQueue(
            SchedulerConfig(
                policy="prefsched",
                max_in_flight=4,
                age_cap_sec=2.0,
                promotion_stride=3,
            )
        )
        q.enqueue(make_payload(doc_a + "q0"), now=0.0)
        q.pop_next(now=0.0)
        q.release_slot()

        # 所有请求都已超时 >= 2.0s：前 2 次仍保前缀命中，第 3 次执行老化晋升
        q.enqueue(make_payload(cold_text + "1"), now=0.5)
        q.enqueue(make_payload(cold_text + "2"), now=0.6)
        q.enqueue(make_payload(doc_a + "q1"), now=0.7)
        q.enqueue(make_payload(doc_a + "q2"), now=0.8)

        p1 = q.pop_next(now=5.0)
        self.assertFalse(p1.dispatch_decision["promoted_by_age"])
        self.assertIn("DocA", serialize_messages(p1.payload["messages"]))
        q.release_slot()

        p2 = q.pop_next(now=5.1)
        self.assertTrue(p2.dispatch_decision["promoted_by_age"])
        self.assertIn("Cold single", serialize_messages(p2.payload["messages"]))
        q.release_slot()

        p3 = q.pop_next(now=5.2)
        self.assertFalse(p3.dispatch_decision["promoted_by_age"])
        self.assertIn("DocA", serialize_messages(p3.payload["messages"]))


class TestMetricsAndMockProxy(unittest.TestCase):
    def test_prometheus_parser_and_summary(self) -> None:
        sample = """
# HELP vllm:prefix_cache_queries_total queries
vllm:prefix_cache_queries_total{engine="0",model_name="gemma"} 1000.0
vllm:prefix_cache_hits_total{engine="0",model_name="gemma"} 650.0
vllm:external_prefix_cache_hits_total{engine="0",model_name="gemma"} 999.0
vllm:kv_cache_usage_perc{engine="0",model_name="gemma"} 0.72
vllm:num_requests_waiting{engine="0",model_name="gemma"} 3.0
"""
        parsed = parse_prometheus_metrics(sample)
        self.assertEqual(parsed["prefix_cache_queries"], 1000.0)
        self.assertEqual(parsed["prefix_cache_hits"], 650.0)
        self.assertAlmostEqual(parsed["gpu_cache_usage_perc"], 0.72)
        self.assertEqual(parsed["num_requests_waiting"], 3.0)

        recs = [
            RequestRecord("r1", "rag_shared", "d1", 0.0, 0.0, 0.2, 0.5, 0.2, 0.01, 0.19, 0.5, 0.03, 1000, 11, 1, False, 10, 0.1, 200),
            RequestRecord("r2", "cold_chat", "c2", 0.1, 0.1, 0.9, 1.2, 0.8, 0.20, 0.60, 1.1, 0.03, 200, 11, 0, True, 0, 0.1, 200),
        ]
        s = summarize_results(
            records=recs,
            total_wall_sec=2.0,
            metrics_before={"prefix_cache_queries": 0.0, "prefix_cache_hits": 0.0},
            metrics_after=parsed,
            metric_samples=[parsed],
            proxy_stats={"age_promotions": 1},
            slo_ttft_sec=1.0,
            slo_tpot_sec=0.05,
        )
        self.assertEqual(s["succeeded"], 2)
        self.assertEqual(s["engine_kv_metrics"]["prefix_cache_hit_rate"], 0.65)
        self.assertEqual(s["slo_goodput_req_s"], 1.0)
        self.assertGreater(jains_fairness_index([0.2, 0.2]), 0.99)

    def test_streaming_proxy_end_to_end(self) -> None:
        import socket
        import threading
        import time
        import uvicorn
        from src.benchmark_runner import ProxyThreadServer, _send_streaming_request
        from src.workload import WorkloadRequest

        def free_port() -> int:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                return int(s.getsockname()[1])

        mock_backend = FastAPI()
        seen_priorities: list[int | None] = []

        @mock_backend.get("/health")
        async def _health():
            return {"ok": True}

        @mock_backend.post("/v1/chat/completions")
        async def _mock_chat(req: Request):
            body = await req.json()
            seen_priorities.append(body.get("priority"))

            async def _sse():
                chunk1 = {"choices": [{"delta": {"content": "hello "}}]}
                chunk2 = {
                    "choices": [{"delta": {"content": "world"}}],
                    "usage": {"prompt_tokens": 300, "completion_tokens": 5},
                }
                yield f"data: {json.dumps(chunk1)}\n\n".encode("utf-8")
                await asyncio.sleep(0.05)
                yield f"data: {json.dumps(chunk2)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"

            return StreamingResponse(_sse(), media_type="text/event-stream")

        backend_port = free_port()
        proxy_port = free_port()
        uv_server = uvicorn.Server(uvicorn.Config(mock_backend, host="127.0.0.1", port=backend_port, log_level="error"))
        t = threading.Thread(target=uv_server.run, daemon=True)
        t.start()
        for _ in range(50):
            try:
                if httpx.get(f"http://127.0.0.1:{backend_port}/health", trust_env=False).status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)

        proxy = ProxyThreadServer(
            f"http://127.0.0.1:{backend_port}",
            SchedulerConfig(policy="prefsched", max_in_flight=2, age_cap_sec=0.05),
            port=proxy_port,
        )
        proxy.start()
        try:
            shared = "Shared context document " * 40
            reqs = [
                WorkloadRequest(f"r{i}", 0.0, shared + f"Q{i}" if i < 3 else "Cold " * 20, 16, "rag_shared" if i < 3 else "cold_chat", "g1" if i < 3 else "cold", 500)
                for i in range(4)
            ]

            async def _run():
                async with httpx.AsyncClient(trust_env=False, timeout=10.0) as client:
                    t0 = time.perf_counter()
                    return await asyncio.gather(*[
                        _send_streaming_request(client, proxy.base_url, "mock-model", r, t0)
                        for r in reqs
                    ])

            records = asyncio.run(_run())
            self.assertEqual(len(records), 4)
            self.assertTrue(all(r.status_code == 200 for r in records))
            self.assertTrue(all(r.ttft_sec is not None and r.tpot_sec is not None for r in records))
            self.assertTrue(all(r.prompt_tokens == 300 and r.completion_tokens == 5 for r in records))
            stats = httpx.get(f"{proxy.base_url}/proxy_stats", trust_env=False).json()
            self.assertEqual(stats["total_dispatched"], 4)
            self.assertEqual(stats["in_flight"], 0)
            self.assertEqual(len(seen_priorities), 4)
        finally:
            proxy.stop()
            uv_server.should_exit = True
            t.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
