#!/usr/bin/env python3
"""Download optional model weights used by RadiaSense experiments.

The brain-tumour checkpoint is third-party work without an explicit licence in
its source repository. Review the source project and dataset terms before use.
Weights are not bundled with RadiaSense.

Usage:
    python scripts/fetch_models.py --brain-tumor
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

BRAIN_TUMOR_URL = (
    "https://raw.githubusercontent.com/KhalidAlHabbash/"
    "Brain-MRI-Cancer-Classification/main/backend/models/best_model.pth"
)


def download(url: str, dest: Path, force: bool = False) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"exists: {dest}")
        return 0
    print(f"downloading {url}")
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        digest = hashlib.sha256()
        with tmp.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 16):
                if chunk:
                    handle.write(chunk)
                    digest.update(chunk)
        tmp.replace(dest)
    print(f"saved: {dest} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"sha256: {digest.hexdigest()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--brain-tumor", action="store_true",
                        help="download the experimental brain-tumour checkpoint")
    parser.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = parser.parse_args(argv)

    if not args.brain_tumor:
        parser.print_help()
        return 2

    print("WARNING: third-party research weights; verify the source repository's licence and dataset terms.")
    return download(BRAIN_TUMOR_URL, MODELS / "brain_tumor_cnn.pth", args.force)


if __name__ == "__main__":
    sys.exit(main())
