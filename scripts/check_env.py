"""Phase 1 环境与 GPU sm_120 / vLLM 冒烟检查脚本。"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from pathlib import Path

os.environ["HF_HOME"] = "/home/xyz/.cache/huggingface"
os.environ["HF_HUB_CACHE"] = "/home/xyz/.cache/huggingface/hub"
os.environ["HF_DATASETS_CACHE"] = "/home/xyz/.cache/huggingface/datasets"


def main() -> None:
    import datasets
    import fastapi
    import matplotlib
    import pandas
    import torch
    import transformers
    import vllm

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
        "vllm": vllm.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "fastapi": fastapi.__version__,
        "pandas": pandas.__version__,
        "matplotlib": matplotlib.__version__,
        "hf_home_effective": os.environ.get("HF_HOME"),
        "disk_free_gb": round(shutil.disk_usage("/home/xyz/CISC8003").free / (1024**3), 2),
    }

    if torch.cuda.is_available():
        a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        b = (a @ a).sum().item()
        info["bf16_matmul_ok"] = True
        info["bf16_matmul_checksum"] = round(b, 4)

    out_path = Path("/home/xyz/CISC8003/results/phase1_env_check.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
