#!/usr/bin/env python3
"""Download small medical-image sample sets for RadiaSense testing.

The script deliberately fetches only a handful of images so the pipeline can be
exercised quickly. It writes JPEG/PNG files that the API accepts (PNG, JPEG,
WEBP) plus a metadata file describing labels and provenance.

Examples:
    python scripts/fetch_samples.py medmnist --subsets pneumoniamnist,chestmnist --per-class 5
    python scripts/fetch_samples.py nih --count 20
    python scripts/fetch_samples.py manifest --input urls.txt --out data/samples/custom

No dataset is bundled with the repository. Check each dataset's license and
terms of use before downloading or redistributing images.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "samples"
DEFAULT_CACHE = ROOT / "data" / "cache"

MEDMNIST_URL = "https://zenodo.org/records/10519652/files/{subset}.npz?download=1"
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"

# Only include label names that are stable and well documented; other subsets
# fall back to numeric label indices.
LABEL_NAMES = {
    "pneumoniamnist": ["normal", "pneumonia"],
    "breastmnist": ["normal", "benign", "malignant"],
    "chestmnist": [
        "atelectasis", "cardiomegaly", "consolidation", "edema", "effusion",
        "emphysema", "fibrosis", "hernia", "infiltration", "mass", "nodule",
        "pleural_thickening", "pneumonia", "pneumothorax",
    ],
}


def log(message: str) -> None:
    print(message, flush=True)


def download_file(url: str, dest: Path, timeout: int, overwrite: bool = False) -> Path:
    """Stream a URL to dest, resuming nothing and cleaning up on failure."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not overwrite:
        log(f"  cached {dest.name}")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        with tmp.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 16):
                if not chunk:
                    continue
                handle.write(chunk)
                done += len(chunk)
                if total:
                    pct = done * 100 // total
                    print(f"\r  {dest.name}: {pct:3d}%", end="", flush=True)
    print()
    tmp.replace(dest)
    return dest


def save_image(image: Image.Image, dest: Path, quality: int, upscale: int) -> None:
    """Save an image as RGB JPEG, optionally resizing small inputs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    image = image.convert("RGB")
    if upscale and max(image.size) < upscale:
        image = image.resize((upscale, upscale), Image.Resampling.NEAREST)
    image.save(dest, format="JPEG", quality=quality)


def fetch_image(url: str, timeout: int) -> Image.Image:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return Image.open(io.BytesIO(response.content))


def label_name(subset: str, label: int) -> str:
    names = LABEL_NAMES.get(subset)
    if names and 0 <= label < len(names):
        return names[label]
    return f"class_{label}"


def command_medmnist(args: argparse.Namespace) -> int:
    out_dir = args.out / "medmnist"
    cache_dir = args.cache / "medmnist"
    manifest: list[dict] = []

    for subset in [s.strip().lower() for s in args.subsets.split(",") if s.strip()]:
        log(f"[medmnist] {subset}")
        npz_path = download_file(
            MEDMNIST_URL.format(subset=subset),
            cache_dir / f"{subset}.npz",
            args.timeout,
            args.overwrite,
        )
        with np.load(npz_path) as data:
            split = args.split
            if f"{split}_images" not in data:
                split = "test" if "test_images" in data else "train"
                log(f"  split '{args.split}' unavailable, using '{split}'")
            images = data[f"{split}_images"]
            labels = data[f"{split}_labels"]

        labels = np.asarray(labels)
        tuples = [tuple(int(v) for v in row) for row in labels.reshape(len(labels), -1)]

        # Round-robin over distinct label combinations so the sample is not
        # dominated by the majority class, capping each combination.
        groups: dict[tuple[int, ...], list[int]] = {}
        for index, key in enumerate(tuples):
            groups.setdefault(key, []).append(index)
        pools = [groups[key][: args.per_class] for key in sorted(groups)]
        picked: list[int] = []
        while len(picked) < args.max_images and any(pools):
            for pool in pools:
                if pool and len(picked) < args.max_images:
                    picked.append(pool.pop(0))

        for index in picked:
            key = tuples[index]
            names = [label_name(subset, value) for value in key]
            stem = f"{subset}_{split}_{index:05d}"
            dest = out_dir / f"{stem}.jpg"
            if dest.exists() and not args.overwrite:
                continue
            save_image(Image.fromarray(images[index]), dest, args.quality, args.upscale)
            manifest.append({
                "file": str(dest.relative_to(ROOT)),
                "dataset": subset,
                "split": split,
                "index": index,
                "label_indices": list(key),
                "label_names": names,
            })
        log(f"  wrote {len(picked)} samples")

    write_manifest(out_dir / "metadata.jsonl", manifest)
    return 0


def command_nih(args: argparse.Namespace) -> int:
    """Download a few NIH ChestX-ray14 rows through the HF datasets server."""
    out_dir = args.out / "nih-chestxray14"
    manifest: list[dict] = []
    offset = args.offset
    failures = 0

    while len(manifest) < args.count:
        length = min(100, args.count - len(manifest) + failures)
        params = {
            "dataset": args.dataset,
            "config": args.config,
            "split": args.split,
            "offset": offset,
            "length": length,
        }
        log(f"[nih] rows offset={offset} length={length}")
        response = requests.get(HF_ROWS_URL, params=params, timeout=args.timeout)
        response.raise_for_status()
        rows = response.json().get("rows", [])
        if not rows:
            log("  no more rows returned by the dataset server")
            break

        for item in rows:
            if len(manifest) >= args.count:
                break
            row = item["row"]
            image_info = row.get("image") or {}
            url = image_info.get("src") if isinstance(image_info, dict) else None
            if not url:
                failures += 1
                continue
            image_id = str(row.get("image_id") or f"row_{offset + item['idx']}")
            stem = Path(image_id).stem.replace(" ", "_")
            dest = out_dir / f"{stem}.jpg"
            if dest.exists() and not args.overwrite:
                manifest.append(read_existing(dest, row, args.dataset))
                continue

            try:
                image = fetch_image(url, args.timeout)
            except requests.RequestException as exc:
                failures += 1
                log(f"  skip {image_id}: {exc}")
                continue

            save_image(image, dest, args.quality, args.upscale)
            labels = row.get("label_names")
            if labels is None:
                labels = [label_name("chestmnist", int(v)) for v in row.get("labels", [])]
            manifest.append({
                "file": str(dest.relative_to(ROOT)),
                "dataset": args.dataset,
                "image_id": image_id,
                "patient_id": row.get("patient_id"),
                "view_position": row.get("view_position"),
                "labels": labels,
            })

        offset += len(rows)

    write_manifest(out_dir / "metadata.jsonl", manifest)
    log(f"  wrote {len(manifest)} samples")
    return 0 if manifest else 1


def read_existing(dest: Path, row: dict, dataset: str) -> dict:
    labels = row.get("label_names") or row.get("labels") or []
    return {
        "file": str(dest.relative_to(ROOT)),
        "dataset": dataset,
        "image_id": row.get("image_id"),
        "patient_id": row.get("patient_id"),
        "view_position": row.get("view_position"),
        "labels": labels,
        "note": "cached",
    }


def iter_manifest_rows(path: Path) -> Iterable[tuple[str, str]]:
    """Yield (url, label) pairs from a text, CSV or JSON-lines file."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return
    if path.suffix.lower() == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            url = (row.get("url") or "").strip()
            if url:
                yield url, (row.get("label") or "").strip()
        return
    if path.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            url = str(row.get("url", "")).strip()
            if url:
                yield url, str(row.get("label", "")).strip()
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        yield parts[0], parts[1].strip() if len(parts) > 1 else ""


def command_manifest(args: argparse.Namespace) -> int:
    source = Path(args.input)
    if not source.is_absolute():
        source = (ROOT / source).resolve()
    if not source.exists():
        log(f"[manifest] not found: {source}")
        return 2

    out_dir = args.out
    manifest: list[dict] = []
    for url, label in iter_manifest_rows(source):
        name = Path(urlparse(url).path).stem
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
        stem = f"{name or 'image'}_{digest}"
        dest = out_dir / f"{stem}.jpg"
        if dest.exists() and not args.overwrite:
            continue
        try:
            image = fetch_image(url, args.timeout)
        except requests.RequestException as exc:
            log(f"[manifest] skip {url}: {exc}")
            continue
        save_image(image, dest, args.quality, args.upscale)
        manifest.append({"file": str(dest.relative_to(ROOT)), "url": url, "label": label})
        log(f"[manifest] {dest.name}")

    write_manifest(out_dir / "metadata.jsonl", manifest)
    log(f"  wrote {len(manifest)} samples")
    return 0 if manifest else 1


def write_manifest(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    log(f"  metadata -> {path.relative_to(ROOT)}")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    common.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="download cache")
    common.add_argument("--timeout", type=int, default=60, help="HTTP timeout in seconds")
    common.add_argument("--quality", type=int, default=92, help="JPEG quality")
    common.add_argument("--upscale", type=int, default=0,
                        help="resize images smaller than N pixels (nearest neighbour)")
    common.add_argument("--overwrite", action="store_true", help="re-download and overwrite")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    medmnist = subparsers.add_parser("medmnist", parents=[common], help="MedMNIST v2 via Zenodo")
    medmnist.add_argument("--subsets", default="pneumoniamnist,chestmnist",
                          help="comma-separated MedMNIST subsets")
    medmnist.add_argument("--split", default="test", choices=["train", "val", "test"])
    medmnist.add_argument("--per-class", type=int, default=5,
                          help="maximum samples per distinct label combination")
    medmnist.add_argument("--max-images", type=int, default=20, help="cap across all classes")
    medmnist.set_defaults(func=command_medmnist)

    nih = subparsers.add_parser("nih", parents=[common], help="NIH ChestX-ray14 rows via Hugging Face")
    nih.add_argument("--dataset", default="timm/nih-chest-xray-14")
    nih.add_argument("--config", default="default")
    nih.add_argument("--split", default="train")
    nih.add_argument("--count", type=int, default=20)
    nih.add_argument("--offset", type=int, default=0)
    nih.set_defaults(func=command_nih)

    manifest = subparsers.add_parser("manifest", parents=[common], help="download URLs from a file")
    manifest.add_argument("--input", required=True, help=".txt, .csv or .jsonl of image URLs")
    manifest.set_defaults(func=command_manifest)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out = args.out.resolve()
    args.cache = args.cache.resolve()
    try:
        return args.func(args)
    except requests.RequestException as exc:
        log(f"network error: {exc}")
        return 1
    except KeyboardInterrupt:
        log("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
