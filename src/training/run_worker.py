"""Subprocess worker that executes a single training run in an isolated process.

Isolating each Hugging Face model load into its own Python process prevents
Windows virtual-memory/safetensors fragmentation across 20+ sequential runs.
"""

from __future__ import annotations

import argparse
import json

from src.utils.hf_env import configure_hf_cache

configure_hf_cache(offline=True)

from src.training.trainer import (
    train_and_eval_multitask,
    train_and_eval_pretrained,
    train_and_eval_scratch,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=["scratch", "pretrained", "multitask"])
    parser.add_argument("--kwargs", required=True, help="JSON-encoded keyword arguments")
    args = parser.parse_args()
    kw = json.loads(args.kwargs)

    if args.kind == "scratch":
        train_and_eval_scratch(**kw)
    elif args.kind == "pretrained":
        train_and_eval_pretrained(**kw)
    else:
        train_and_eval_multitask(**kw)


if __name__ == "__main__":
    main()
