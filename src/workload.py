"""可复现负载生成器：基于 HotpotQA（共享上下文）、ShareGPT_V3（冷背景请求）与 BurstGPT（真实到达分布）。"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

HOTPOT_PATH = Path("/home/xyz/CISC8003/data/hotpot_qa/hotpot_validation.jsonl")
SHAREGPT_PATH = Path("/home/xyz/CISC8003/data/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json")
BURSTGPT_PATH = Path("/home/xyz/CISC8003/data/burstgpt/data/BurstGPT_without_fails_1.csv")

RAG_QUERY_TEMPLATES = (
    "Answer the following question concisely in 1-2 sentences based only on the provided documents.\nQuestion: {q}",
    "Extract the key facts and entities from the documents to answer: {q}",
    "Summarize the relevant evidence in the documents and state the answer to: {q}",
    "Based strictly on the passage above, provide a direct answer and brief justification for: {q}",
    "Identify which document supports the answer and reply concisely: {q}",
    "Provide a short factual answer (under 40 words) to: {q}",
)


@dataclass(frozen=True)
class WorkloadRequest:
    req_id: str
    arrival_offset_sec: float
    prompt: str
    max_tokens: int
    request_kind: Literal["rag_shared", "cold_chat"]
    prefix_group_id: str
    approx_prompt_chars: int


@dataclass(frozen=True)
class WorkloadConfig:
    num_requests: int = 240
    num_hot_docs: int = 32
    cold_ratio: float = 0.25
    skew_mode: Literal["zipf", "uniform"] = "zipf"
    zipf_alpha: float = 1.0
    arrival_mode: Literal["poisson", "burstgpt"] = "burstgpt"
    mean_qps: float = 4.0
    rag_max_tokens: int = 64
    cold_max_tokens: int = 64
    min_doc_chars: int = 3200
    max_doc_chars: int = 6200
    seed: int = 42


def _format_hotpot_context(row: dict) -> str:
    titles = row["context"]["title"]
    sents_list = row["context"]["sentences"]
    blocks = []
    for title, sents in zip(titles, sents_list):
        body = " ".join(s.strip() for s in sents if s.strip())
        blocks.append(f"[{title}] {body}")
    return (
        "You are a precise technical assistant. Read the reference documents carefully.\n"
        "### Reference Documents:\n"
        + "\n".join(blocks)
        + "\n### Task:\n"
    )


def load_hotpot_documents(
    path: Path = HOTPOT_PATH,
    min_chars: int = 3200,
    max_chars: int = 6200,
    limit: int = 512,
) -> list[dict]:
    """筛选长度落在受控区间内的 HotpotQA 文档，保证显存容量实验可控。"""
    docs: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            prefix = _format_hotpot_context(row)
            if min_chars <= len(prefix) <= max_chars:
                docs.append({
                    "doc_id": f"hp_{row['id']}",
                    "prefix": prefix,
                    "question": row["question"].strip(),
                })
                if len(docs) >= limit:
                    break
    if not docs:
        raise ValueError(f"No HotpotQA docs matched [{min_chars}, {max_chars}] chars in {path}")
    return docs


def load_sharegpt_prompts(
    path: Path = SHAREGPT_PATH,
    min_chars: int = 200,
    max_chars: int = 1800,
    limit: int = 1000,
) -> list[str]:
    """加载非共享冷请求（单轮首句）。"""
    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    prompts: list[str] = []
    for rec in records:
        convs = rec.get("conversations") or []
        if not convs:
            continue
        first = convs[0]
        if first.get("from") not in ("human", "user"):
            continue
        text = (first.get("value") or "").strip()
        if min_chars <= len(text) <= max_chars:
            prompts.append(text)
            if len(prompts) >= limit:
                break
    if not prompts:
        raise ValueError(f"No ShareGPT prompts matched [{min_chars}, {max_chars}] chars in {path}")
    return prompts


def sample_burstgpt_offsets(
    num_requests: int,
    mean_qps: float,
    path: Path = BURSTGPT_PATH,
    seed: int = 42,
) -> list[float]:
    """从 BurstGPT 真实时间窗提取高突发性到达间隔，并缩放到目标平均 QPS。"""
    if num_requests <= 0:
        return []
    if num_requests == 1:
        return [0.0]

    # 扫描前 100,000 行寻找一个平滑包含明显峰谷的窗口
    timestamps: list[float] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            timestamps.append(float(row["Timestamp"]))
            if idx >= 100_000:
                break

    # 寻找长度为 num_requests、总跨度最短的连续密集窗口（保留真实突发脉冲特性）
    if len(timestamps) < num_requests:
        raise ValueError(f"BurstGPT has fewer than {num_requests} rows")

    rng = random.Random(seed)
    step = max(1, num_requests // 4)
    best_windows: list[tuple[float, int]] = []
    for start in range(0, len(timestamps) - num_requests, step):
        span = timestamps[start + num_requests - 1] - timestamps[start]
        if span > 0:
            best_windows.append((span, start))
    best_windows.sort(key=lambda x: x[0])
    top_pool = best_windows[: min(5, len(best_windows))]
    _, chosen_start = rng.choice(top_pool)

    sub_ts = timestamps[chosen_start : chosen_start + num_requests]
    raw_span = max(1e-6, sub_ts[-1] - sub_ts[0])
    target_span = (num_requests - 1) / max(1e-6, mean_qps)
    scale = target_span / raw_span
    return [round((t - sub_ts[0]) * scale, 6) for t in sub_ts]


def sample_poisson_offsets(num_requests: int, mean_qps: float, seed: int = 42) -> list[float]:
    if num_requests <= 0:
        return []
    rng = random.Random(seed)
    t = 0.0
    offsets = [0.0]
    for _ in range(1, num_requests):
        t += rng.expovariate(mean_qps)
        offsets.append(round(t, 6))
    return offsets


def _zipf_weights(n: int, alpha: float) -> list[float]:
    raw = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    total = sum(raw)
    return [w / total for w in raw]


def generate_workload(cfg: WorkloadConfig) -> list[WorkloadRequest]:
    """生成确定性流式混合工作负载。"""
    rng = random.Random(cfg.seed)
    docs = load_hotpot_documents(
        min_chars=cfg.min_doc_chars,
        max_chars=cfg.max_doc_chars,
        limit=max(256, cfg.num_hot_docs * 2),
    )
    rng.shuffle(docs)
    active_docs = docs[: cfg.num_hot_docs]
    if len(active_docs) < cfg.num_hot_docs:
        raise ValueError(
            f"Requested {cfg.num_hot_docs} docs, only {len(active_docs)} available in length range"
        )

    cold_pool = load_sharegpt_prompts(limit=max(500, cfg.num_requests))
    rng.shuffle(cold_pool)

    if cfg.arrival_mode == "burstgpt":
        offsets = sample_burstgpt_offsets(cfg.num_requests, cfg.mean_qps, seed=cfg.seed)
    else:
        offsets = sample_poisson_offsets(cfg.num_requests, cfg.mean_qps, seed=cfg.seed)

    weights = (
        _zipf_weights(len(active_docs), cfg.zipf_alpha)
        if cfg.skew_mode == "zipf"
        else [1.0 / len(active_docs)] * len(active_docs)
    )

    doc_visit_counter: dict[str, int] = {}
    cold_idx = 0
    requests: list[WorkloadRequest] = []
    for i, ts in enumerate(offsets):
        is_cold = rng.random() < cfg.cold_ratio
        if is_cold:
            prompt = cold_pool[cold_idx % len(cold_pool)]
            cold_idx += 1
            requests.append(
                WorkloadRequest(
                    req_id=f"req_{i:04d}",
                    arrival_offset_sec=ts,
                    prompt=prompt,
                    max_tokens=cfg.cold_max_tokens,
                    request_kind="cold_chat",
                    prefix_group_id=f"cold_{i:04d}",
                    approx_prompt_chars=len(prompt),
                )
            )
        else:
            doc = rng.choices(active_docs, weights=weights, k=1)[0]
            doc_id = doc["doc_id"]
            visit = doc_visit_counter.get(doc_id, 0)
            doc_visit_counter[doc_id] = visit + 1
            tpl = RAG_QUERY_TEMPLATES[visit % len(RAG_QUERY_TEMPLATES)]
            # 在末尾附带轻微变化确保每个请求查询不同、前缀完全一致
            suffix = tpl.format(q=doc["question"]) + f" [Query-ID: {visit + 1}]"
            prompt = doc["prefix"] + suffix
            requests.append(
                WorkloadRequest(
                    req_id=f"req_{i:04d}",
                    arrival_offset_sec=ts,
                    prompt=prompt,
                    max_tokens=cfg.rag_max_tokens,
                    request_kind="rag_shared",
                    prefix_group_id=doc_id,
                    approx_prompt_chars=len(prompt),
                )
            )

    return requests


def save_workload(requests: list[WorkloadRequest], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for req in requests:
            f.write(json.dumps(asdict(req), ensure_ascii=False) + "\n")


def load_workload(path: Path) -> list[WorkloadRequest]:
    rows: list[WorkloadRequest] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(WorkloadRequest(**json.loads(line)))
    return rows


def summarize_workload(requests: list[WorkloadRequest]) -> dict:
    rag_reqs = [r for r in requests if r.request_kind == "rag_shared"]
    cold_reqs = [r for r in requests if r.request_kind == "cold_chat"]
    distinct_groups = len({r.prefix_group_id for r in rag_reqs})
    span = requests[-1].arrival_offset_sec - requests[0].arrival_offset_sec if len(requests) > 1 else 0.0
    deltas = [
        requests[i].arrival_offset_sec - requests[i - 1].arrival_offset_sec
        for i in range(1, len(requests))
    ]
    mean_d = sum(deltas) / len(deltas) if deltas else 0.0
    std_d = math.sqrt(sum((d - mean_d) ** 2 for d in deltas) / len(deltas)) if deltas else 0.0
    return {
        "total_requests": len(requests),
        "rag_shared_count": len(rag_reqs),
        "cold_chat_count": len(cold_reqs),
        "distinct_hot_groups": distinct_groups,
        "trace_duration_sec": round(span, 3),
        "effective_mean_qps": round((len(requests) - 1) / span, 3) if span > 0 else 0.0,
        "interarrival_cv": round(std_d / mean_d, 3) if mean_d > 0 else 0.0,
    }
