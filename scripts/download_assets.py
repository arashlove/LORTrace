"""Download the data (~58 MB) and the LoRA adapters (~1.6 GB) from the Hugging Face Hub.

The data goes to data/ and the adapters to weights/<model>/adapter/. The repo ids and
pinned revisions are set in configs/assets.yaml.

Examples:
    uv run python scripts/download_assets.py                  # data and all 15 adapters
    uv run python scripts/download_assets.py --only data      # enough for preprocessing and the labels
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
    parser.add_argument("--only", choices=["data", "weights"], help="Download just one of the two.")
    parser.add_argument("--models", nargs="+", metavar="NAME", help="Adapter subset (default: all).")
    args = parser.parse_args()

    assets = yaml.safe_load((ROOT / "configs" / "assets.yaml").read_text(encoding="utf-8"))
    for key in ("data", "weights"):
        if args.only and args.only != key:
            continue
        spec = assets[key]
        dest = ROOT / spec["local_dir"]
        print(f"Downloading {key} from {spec['repo_id']}@{spec['revision']} -> {dest.relative_to(ROOT)}")
        snapshot_download(
            repo_id=spec["repo_id"],
            repo_type=spec["repo_type"],
            revision=spec["revision"],
            local_dir=dest,
            allow_patterns=[f"{m}/*" for m in args.models] if key == "weights" and args.models else None,
            # data/README.md is in git, so keep the repository's copy.
            ignore_patterns=["README.md", ".gitattributes"] if key == "data" else None,
        )
    print("Done.")


if __name__ == "__main__":
    main()
