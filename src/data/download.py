"""Download all verified public datasets into data/raw/ with checksums & provenance logs.

Never commits licensed raw data to git. Run via:
    python -m src.data.download
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict

import requests

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"

DATASET_SOURCES: Dict[str, Dict[str, str]] = {
    "lince_lid_msaea.csv": {
        "url": "https://huggingface.co/datasets/CodeMixBench/CodeMixBench/resolve/main/lid/lid_msaea.csv",
        "source": "CodeMixBench/CodeMixBench (LinCE lid_msaea mirror, Apache-2.0)",
    },
    "lince_lid_hineng.csv": {
        "url": "https://huggingface.co/datasets/CodeMixBench/CodeMixBench/resolve/main/lid/lid_hineng.csv",
        "source": "CodeMixBench/CodeMixBench (LinCE lid_hineng mirror, Apache-2.0)",
    },
    "lince_lid_spaeng.csv": {
        "url": "https://huggingface.co/datasets/CodeMixBench/CodeMixBench/resolve/main/lid/lid_spaeng.csv",
        "source": "CodeMixBench/CodeMixBench (LinCE lid_spaeng mirror, Apache-2.0)",
    },
    "baec_aec.xml": {
        "url": "https://raw.githubusercontent.com/TaghreedT/BAEC/master/AEC.xml",
        "source": "TaghreedT/BAEC (Bangor Arabic-English Code-Switching Corpus)",
    },
    "arsas_train.parquet": {
        "url": "https://huggingface.co/datasets/arbml/ArSAS/resolve/main/data/train-00000-of-00001-34595f80773a1fab.parquet",
        "source": "arbml/ArSAS (Arabic Speech-Act and Sentiment Corpus)",
    },
    "astd_train.parquet": {
        "url": "https://huggingface.co/datasets/arbml/ASTD/resolve/main/data/train-00000-of-00001.parquet",
        "source": "arbml/ASTD (Arabic Sentiment Tweets Dataset)",
    },
    "arabizi_transliteration.parquet": {
        "url": "https://huggingface.co/datasets/arbml/Arabizi_Transliteration/resolve/main/data/train-00000-of-00001-600f00d132ab2179.parquet",
        "source": "arbml/Arabizi_Transliteration (Arabizi-Arabic gold pairs)",
    },
}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a downloaded file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_all(raw_dir: Path = RAW_DIR, force: bool = False) -> Dict[str, dict]:
    """Download all configured datasets into ``raw_dir`` and write manifest.json."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, dict] = {}

    for filename, meta in DATASET_SOURCES.items():
        dest = raw_dir / filename
        if dest.exists() and not force and dest.stat().st_size > 0:
            print(f"[skip] {filename} already exists ({dest.stat().st_size} bytes)")
        else:
            print(f"[download] {filename} <- {meta['url']}")
            resp = requests.get(meta["url"], timeout=60, stream=True)
            resp.raise_for_status()
            with dest.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            print(f"  saved {dest.stat().st_size} bytes")

        manifest[filename] = {
            "source": meta["source"],
            "url": meta["url"],
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }

    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] Wrote manifest to {manifest_path}")
    return manifest


if __name__ == "__main__":
    download_all()
