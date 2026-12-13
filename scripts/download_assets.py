"""Download the LoRA adapters from the Hugging Face Hub (~1.6 GB for all 15).

The data is already in the repository (data/). The repo id and pinned revision are
set in configs/assets.yaml.

Examples:
    uv run python scripts/download_assets.py
    uv run python scripts/download_assets.py --models gemma-3-270m mistral-7b-v0.3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", metavar="NAME", help="Adapter subset (default: all).")
    args = parser.parse_args()

    spec = yaml.safe_load((ROOT / "configs" / "assets.yaml").read_text(encoding="utf-8"))["weights"]
    dest = ROOT / spec["local_dir"]
    print(f"Downloading adapters from {spec['repo_id']}@{spec['revision']} -> {dest.relative_to(ROOT)}")
    snapshot_download(
        repo_id=spec["repo_id"],
        repo_type=spec["repo_type"],
        revision=spec["revision"],
        local_dir=dest,
        allow_patterns=[f"{m}/*" for m in args.models] if args.models else None,
    )
    print("Adapters downloaded.")


if __name__ == "__main__":
    main()
