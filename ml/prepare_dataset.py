"""Prepare steel defect datasets for the CNN pipeline.

Expected output:
data/processed/
  train/<class>/*.jpg
  val/<class>/*.jpg
  test/<class>/*.jpg
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import stat
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
NEU_PREFIXES = [
    "rolled-in_scale",
    "pitted_surface",
    "crazing",
    "inclusion",
    "patches",
    "scratches",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Folder downloaded from Kaggle/GitHub")
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    classes = discover_class_folders(args.source)
    if not classes:
        classes = discover_flat_neu_images(args.source)

    if not classes:
        raise SystemExit(
            "No images found. Keep images in class-named folders or use NEU filenames such as pitted_surface_1.jpg."
        )

    if args.out.exists():
        shutil.rmtree(args.out, onexc=remove_readonly)

    for class_name, images in classes.items():
        random.shuffle(images)
        train_end = int(len(images) * args.train)
        val_end = train_end + int(len(images) * args.val)
        splits = {
            "train": images[:train_end],
            "val": images[train_end:val_end],
            "test": images[val_end:],
        }

        for split_name, split_images in splits.items():
            target_dir = args.out / split_name / normalize_class_name(class_name)
            target_dir.mkdir(parents=True, exist_ok=True)
            for image_path in split_images:
                shutil.copy2(image_path, target_dir / image_path.name)

    print(f"Prepared dataset at {args.out}")
    for split in ["train", "val", "test"]:
        count = len(list((args.out / split).rglob("*.*")))
        print(f"{split}: {count} images")


def discover_class_folders(source: Path) -> dict[str, list[Path]]:
    classes: dict[str, list[Path]] = {}
    for folder in source.rglob("*"):
        if not folder.is_dir():
            continue
        if folder.name.lower() in {"images", "validation_images", "workflow_images"}:
            continue
        images = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
        if images:
            classes[folder.name] = images
    return classes


def discover_flat_neu_images(source: Path) -> dict[str, list[Path]]:
    classes: dict[str, list[Path]] = {}
    candidate_roots = [source / "IMAGES", source / "Validation_Images", source]
    for root in candidate_roots:
        if not root.exists():
            continue
        for image_path in root.iterdir():
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            class_name = class_from_filename(image_path.name)
            if class_name:
                classes.setdefault(class_name, []).append(image_path)
    return classes


def class_from_filename(filename: str) -> str | None:
    lower = filename.lower()
    for prefix in NEU_PREFIXES:
        if lower.startswith(prefix):
            return prefix
    return None


def normalize_class_name(name: str) -> str:
    text = name.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "cr": "crack",
        "crazing": "crack",
        "sc": "scratch",
        "scratches": "scratch",
        "in": "inclusion",
        "patches": "patches",
        "ps": "pitted_surface",
        "pitted_surface": "pitted_surface",
        "rolled_in_scale": "rolled_scale",
        "normal": "normal",
    }
    return aliases.get(text, text)


def remove_readonly(function, path, _excinfo) -> None:
    os.chmod(path, stat.S_IWRITE)
    function(path)


if __name__ == "__main__":
    main()
