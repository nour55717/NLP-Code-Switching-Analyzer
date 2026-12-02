"""Point Hugging Face cache to workspace .hf_cache on D: when present."""

from __future__ import annotations

import os
from pathlib import Path


def configure_hf_cache(offline: bool = False) -> Path:
    root = Path(__file__).resolve().parents[2]
    hf_dir = root / ".hf_cache"
    if hf_dir.exists():
        os.environ.setdefault("HF_HOME", str(hf_dir))
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_ENABLE_PARALLEL_LOADING", "FALSE")
    return hf_dir
