"""Phase 1 数据集与模型准备脚本（复用本地缓存 + 下载 A1 负载数据）。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

os.environ["HF_HOME"] = "/home/xyz/.cache/huggingface"
os.environ["HF_HUB_CACHE"] = "/home/xyz/.cache/huggingface/hub"
os.environ["HF_DATASETS_CACHE"] = "/home/xyz/.cache/huggingface/datasets"


def sha256_prefix(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(chunk_bytes))
    return h.hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare A1 datasets and models")
    parser.add_argument(
        "--download-qwen3",
        action="store_true",
        help="Also download Qwen/Qwen3-8B (~15-16 GB) for standard GQA cross-architecture evaluation.",
    )
    args = parser.parse_args()

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
    from transformers import AutoTokenizer

    data_root = Path("/home/xyz/CISC8003/data")
    data_root.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hf_home": os.environ["HF_HOME"],
        "models": {},
        "datasets": {},
    }

    # 1. 验证本地已缓存的 google/gemma-3-4b-it
    gemma_path = Path(
        snapshot_download("google/gemma-3-4b-it", local_files_only=True)
    )
    tok = AutoTokenizer.from_pretrained(str(gemma_path), local_files_only=True)
    manifest["models"]["google/gemma-3-4b-it"] = {
        "status": "cached_verified",
        "snapshot_path": str(gemma_path),
        "vocab_size": len(tok),
    }
    print(f"[OK] Verified cached google/gemma-3-4b-it at {gemma_path} (vocab={len(tok)})")

    # 2. 可选下载 Qwen/Qwen3-8B（标准 GQA 对照架构）
    if args.download_qwen3:
        print("[INFO] Downloading/verifying Qwen/Qwen3-8B...")
        qwen_path = Path(snapshot_download("Qwen/Qwen3-8B"))
        qtok = AutoTokenizer.from_pretrained(str(qwen_path), local_files_only=True)
        manifest["models"]["Qwen/Qwen3-8B"] = {
            "status": "downloaded_verified",
            "snapshot_path": str(qwen_path),
            "vocab_size": len(qtok),
        }
        print(f"[OK] Ready Qwen/Qwen3-8B at {qwen_path} (vocab={len(qtok)})")

    # 3. 验证并导出本地缓存的 hotpot_qa (validation split)
    hotpot_ds = load_dataset("hotpot_qa", "distractor", split="validation")
    hotpot_dir = data_root / "hotpot_qa"
    hotpot_dir.mkdir(parents=True, exist_ok=True)
    hotpot_jsonl = hotpot_dir / "hotpot_validation.jsonl"
    if not hotpot_jsonl.exists():
        hotpot_ds.to_json(str(hotpot_jsonl), orient="records", lines=True, force_ascii=False)
    manifest["datasets"]["hotpot_qa"] = {
        "split": "distractor/validation",
        "rows": len(hotpot_ds),
        "exported_path": str(hotpot_jsonl),
        "size_mb": round(hotpot_jsonl.stat().st_size / (1024**2), 2),
        "sha256_head16": sha256_prefix(hotpot_jsonl),
    }
    print(f"[OK] Ready hotpot_qa validation: {len(hotpot_ds)} rows ({manifest['datasets']['hotpot_qa']['size_mb']} MB)")

    # 4. 下载 ShareGPT_V3_unfiltered_cleaned_split.json (~673 MB)
    sharegpt_dir = data_root / "sharegpt"
    sharegpt_dir.mkdir(parents=True, exist_ok=True)
    sharegpt_file = Path(
        hf_hub_download(
            repo_id="anon8231489123/ShareGPT_Vicuna_unfiltered",
            filename="ShareGPT_V3_unfiltered_cleaned_split.json",
            repo_type="dataset",
            local_dir=str(sharegpt_dir),
        )
    )
    with sharegpt_file.open("r", encoding="utf-8") as f:
        sharegpt_records = json.load(f)
    manifest["datasets"]["sharegpt_v3"] = {
        "repo": "anon8231489123/ShareGPT_Vicuna_unfiltered",
        "filename": sharegpt_file.name,
        "local_path": str(sharegpt_file),
        "conversations": len(sharegpt_records),
        "size_mb": round(sharegpt_file.stat().st_size / (1024**2), 2),
        "sha256_head16": sha256_prefix(sharegpt_file),
    }
    print(f"[OK] Ready ShareGPT_V3: {len(sharegpt_records)} conversations ({manifest['datasets']['sharegpt_v3']['size_mb']} MB)")

    # 5. 下载 BurstGPT 主轨迹 CSV（仅拉取单个主 trace 文件以保持简洁与省空间）
    burst_dir = data_root / "burstgpt"
    burst_dir.mkdir(parents=True, exist_ok=True)
    repo_files = list_repo_files("lzzmm/BurstGPT", repo_type="dataset")
    csv_files = sorted(f for f in repo_files if f.endswith(".csv"))
    preferred = [
        f for f in csv_files
        if "without_fails" in f.lower() and ("1" in f or "part" not in f.lower())
    ]
    target_csv = preferred[0] if preferred else csv_files[0]
    burst_file = Path(
        hf_hub_download(
            repo_id="lzzmm/BurstGPT",
            filename=target_csv,
            repo_type="dataset",
            local_dir=str(burst_dir),
        )
    )
    with burst_file.open("r", encoding="utf-8", errors="replace") as f:
        line_count = sum(1 for _ in f) - 1
    manifest["datasets"]["burstgpt"] = {
        "repo": "lzzmm/BurstGPT",
        "available_csvs": csv_files,
        "selected_file": target_csv,
        "local_path": str(burst_file),
        "rows": line_count,
        "size_mb": round(burst_file.stat().st_size / (1024**2), 2),
        "sha256_head16": sha256_prefix(burst_file),
    }
    print(f"[OK] Ready BurstGPT ({target_csv}): {line_count} rows ({manifest['datasets']['burstgpt']['size_mb']} MB)")

    manifest["disk_free_gb_after"] = round(shutil.disk_usage("/home/xyz/CISC8003").free / (1024**3), 2)
    out_manifest = Path("/home/xyz/CISC8003/results/phase1_data_manifest.json")
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"[DONE] Saved manifest to {out_manifest} (Disk free: {manifest['disk_free_gb_after']} GB)")


if __name__ == "__main__":
    main()
