"""内容驱动的块对齐前缀指纹提取与影子 LRU KV 驻留追踪器。"""

from __future__ import annotations

import hashlib
from collections import Counter, OrderedDict
from dataclasses import dataclass


def serialize_messages(messages: list[dict]) -> str:
    """将 OpenAI chat messages 确定性序列化，用于前缀块切分。"""
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, list):
            text_chunks = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            content_str = "\n".join(text_chunks)
        else:
            content_str = str(content)
        parts.append(f"<|{role}|>\n{content_str}")
    return "\n".join(parts)


@dataclass(frozen=True)
class PrefixFingerprint:
    prompt_chars: int
    block_hashes: tuple[str, ...]

    @property
    def num_blocks(self) -> int:
        return len(self.block_hashes)


class PrefixExtractor:
    """将输入 Prompt 切分为链式 SHA-256 前缀块，模拟引擎 Paged/Radix 块对齐匹配。"""

    def __init__(
        self,
        block_chars: int = 256,
        min_shared_blocks: int = 3,
        max_prefix_blocks: int = 40,
    ) -> None:
        if block_chars <= 0:
            raise ValueError("block_chars must be positive")
        self.block_chars = block_chars
        self.min_shared_blocks = min_shared_blocks
        self.max_prefix_blocks = max_prefix_blocks

    def extract(self, text: str) -> PrefixFingerprint:
        n_blocks = min(self.max_prefix_blocks, len(text) // self.block_chars)
        hashes: list[str] = []
        parent = "ROOT"
        for i in range(n_blocks):
            chunk = text[i * self.block_chars : (i + 1) * self.block_chars]
            digest = hashlib.blake2b(
                f"{parent}:{chunk}".encode("utf-8"), digest_size=12
            ).hexdigest()
            hashes.append(digest)
            parent = digest
        return PrefixFingerprint(prompt_chars=len(text), block_hashes=tuple(hashes))


class ShadowPrefixCache:
    """网关侧近似 LRU 影子 KV 缓存模型，用于预测哪些前缀块仍热驻留在 GPU VRAM 中。"""

    def __init__(self, capacity_blocks: int = 450, min_shared_blocks: int = 3) -> None:
        if capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be positive")
        self.capacity_blocks = capacity_blocks
        self.min_shared_blocks = min_shared_blocks
        self._lru: OrderedDict[str, None] = OrderedDict()

    def count_contiguous_hits(self, fp: PrefixFingerprint) -> int:
        hits = 0
        for h in fp.block_hashes:
            if h in self._lru:
                hits += 1
            else:
                break
        return hits if hits >= self.min_shared_blocks else 0

    def record_dispatch(self, fp: PrefixFingerprint, extra_decode_blocks: int = 1) -> None:
        """在向后端派发请求时更新近似 KV 块占有与 LRU 顺序。"""
        for h in fp.block_hashes:
            if h in self._lru:
                self._lru.move_to_end(h)
            else:
                self._lru[h] = None

        # 为生成阶段及未对齐尾部保留少量匿名占用槽位，真实模拟冷请求造成的驱逐压力
        anon_prefix = f"anon_{len(self._lru)}_{id(fp)}"
        for j in range(max(1, extra_decode_blocks)):
            self._lru[f"{anon_prefix}_{j}"] = None

        while len(self._lru) > self.capacity_blocks:
            self._lru.popitem(last=False)

    def clear(self) -> None:
        self._lru.clear()

    def __len__(self) -> int:
        return len(self._lru)


class QueuedPeerIndex:
    """统计排队中与其他请求共享深度前缀块的数量，支持同组聚批。"""

    def __init__(self, min_shared_blocks: int = 3) -> None:
        self.min_shared_blocks = min_shared_blocks
        self._counts: Counter[str] = Counter()

    def add(self, fp: PrefixFingerprint) -> None:
        for h in fp.block_hashes[self.min_shared_blocks - 1 :]:
            self._counts[h] += 1

    def remove(self, fp: PrefixFingerprint) -> None:
        for h in fp.block_hashes[self.min_shared_blocks - 1 :]:
            cur = self._counts.get(h, 0)
            if cur <= 1:
                self._counts.pop(h, None)
            else:
                self._counts[h] = cur - 1

    def shared_peer_blocks(self, fp: PrefixFingerprint) -> int:
        """返回与队列中其他至少 1 个请求共享的深度块数。"""
        shared = 0
        for h in fp.block_hashes[self.min_shared_blocks - 1 :]:
            if self._counts.get(h, 0) > 1:
                shared += 1
        return shared
