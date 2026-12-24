"""
Paired comparison of restoration methods on identical images.

Run from the repository root:

    python -m vision.src.restoration.compare_restoration --data-root DIR \
        --checkpoint cnn_v1=path/best_model.pt color_unet=path/best.pt

Every method receives the same 256x256 images and is scored two ways:
- against the clean reference: does the result look like the target?
- against the degraded input: how little did the method change the image?

Ajith et al. (ICMIP 2024) report only the second kind. It is included to
reproduce their protocol, but it cannot rank restoration quality: returning
the input unchanged obtains a perfect score.

The default split is `val`. Use `--split test` once, for the final table.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity

from vision.src.restoration.classical import restore_classical_pipeline
from vision.src.restoration.inference import CNNRestorer
from vision.src.restoration.models import load_model
from vision.src.restoration.paired_data import FOLDER_SUFFIXES, PairedImages
from vision.src.restoration.reference_method import restore_reference_pipeline

VISION_ROOT = Path(__file__).resolve().parents[2]
METRICS = ("psnr", "ssim", "psnr_input", "ssim_input")
PSNR_CAP = 100.0  # stands for "identical images", whose PSNR is infinite

Method = Callable[[np.ndarray], np.ndarray]


def psnr(first: np.ndarray, second: np.ndarray) -> float:
    mse = np.mean((first.astype(np.float64) - second.astype(np.float64)) ** 2)
    if mse == 0:
        return PSNR_CAP
    return float(min(PSNR_CAP, 10 * np.log10(255.0**2 / mse)))


def ssim(first: np.ndarray, second: np.ndarray) -> float:
    return float(structural_similarity(first, second, channel_axis=-1))


def score(
    degraded: np.ndarray, reference: np.ndarray, restored: np.ndarray
) -> dict[str, float]:
    return {
        "psnr": psnr(reference, restored),
        "ssim": ssim(reference, restored),
        "psnr_input": psnr(degraded, restored),
        "ssim_input": ssim(degraded, restored),
    }


def paired_difference(
    values: np.ndarray, baseline: np.ndarray, seed: int = 0
) -> dict[str, float]:
    """Mean per-image difference with a 95% bootstrap confidence interval."""
    difference = values - baseline
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(difference), size=(5_000, len(difference)))
    low, high = np.percentile(difference[samples].mean(axis=1), [2.5, 97.5])
    return {
        "mean": float(difference.mean()),
        "low": float(low),
        "high": float(high),
        "wins": float((difference > 0).mean()),
    }


def _to_bgr(image: torch.Tensor) -> np.ndarray:
    rgb = image.permute(1, 2, 0).contiguous().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def build_methods(checkpoints: dict[str, Path]) -> dict[str, Method]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods: dict[str, Method] = {
        "input": lambda image: image,
        "classical": restore_classical_pipeline,
        "ajith2024": restore_reference_pipeline,
    }
    for name, path in checkpoints.items():
        if name in methods:
            raise ValueError(f"Method name {name!r} is reserved")
        model = load_model(path, device)
        methods[name] = CNNRestorer(model=model, device=device).restore
    return methods


def evaluate(
    data: PairedImages, methods: dict[str, Method], gallery_dir: Path, gallery: int
) -> list[dict]:
    """Score every method on every image and save a few side-by-side strips."""
    gallery_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    shown: dict[str, int] = {}

    for index, (label, filename) in enumerate(zip(data.labels, data.filenames)):
        degraded = _to_bgr(data.degraded[index])
        reference = _to_bgr(data.reference[index])
        strip = []

        for name, method in methods.items():
            restored = method(degraded.copy())
            strip.append(restored)
            rows.append(
                {
                    "dataset": label,
                    "filename": filename,
                    "method": name,
                    **score(degraded, reference, restored),
                }
            )

        if shown.get(label, 0) < gallery:
            shown[label] = shown.get(label, 0) + 1
            path = gallery_dir / f"{label}__{Path(filename).stem}.jpg"
            cv2.imwrite(str(path), np.hstack([*strip, reference]))

    return rows


def _values(rows: list[dict], label: str, method: str, metric: str) -> np.ndarray:
    return np.array(
        [
            row[metric]
            for row in rows
            if row["method"] == method and label in ("All", row["dataset"])
        ]
    )


def build_report(rows: list[dict], methods: list[str], split: str) -> str:
    """Format the results as markdown, one table per dataset."""
    labels = [*dict.fromkeys(row["dataset"] for row in rows)]
    if len(labels) > 1:
        labels.append("All")
    lines = [f"# Restoration comparison ({split} split, 256x256)", ""]

    for label in labels:
        n = len(_values(rows, label, methods[0], "psnr"))
        lines += [
            f"## {label} (n={n})",
            "",
            "| Method | PSNR vs reference | SSIM vs reference "
            "| PSNR vs input | SSIM vs input |",
            "|---|---|---|---|---|",
        ]
        for method in methods:
            cells = []
            for metric in METRICS:
                values = _values(rows, label, method, metric)
                digits = 2 if metric.startswith("psnr") else 4
                cells.append(f"{values.mean():.{digits}f} ± {values.std():.{digits}f}")
            lines.append(f"| {method} | {' | '.join(cells)} |")

        lines += [
            "",
            "PSNR gain over the unprocessed input, per image:",
            "",
            "| Method | Mean gain (dB) | 95% CI | Images improved |",
            "|---|---|---|---|",
        ]
        baseline = _values(rows, label, "input", "psnr")
        for method in methods:
            if method == "input":
                continue
            gain = paired_difference(_values(rows, label, method, "psnr"), baseline)
            lines.append(
                f"| {method} | {gain['mean']:+.2f} "
                f"| {gain['low']:+.2f} to {gain['high']:+.2f} "
                f"| {gain['wins']:.0%} |"
            )
        lines.append("")

    lines += [
        "`PSNR/SSIM vs input` measure how little the image changed, not how "
        "good it is: the unprocessed input scores perfectly "
        f"(PSNR shown as {PSNR_CAP:.0f}).",
        "",
    ]
    return "\n".join(lines)


def _parse_checkpoint(text: str) -> tuple[str, Path]:
    name, separator, path = text.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--data-root", type=Path, default=VISION_ROOT / "data" / "public_datasets"
    )
    parser.add_argument(
        "--checkpoint", type=_parse_checkpoint, nargs="*", default=[]
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=list(FOLDER_SUFFIXES),
        default=list(FOLDER_SUFFIXES),
    )
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--output",
        type=Path,
        default=VISION_ROOT / "data" / "processed" / "restoration_comparison",
    )
    parser.add_argument("--gallery", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    methods = build_methods(dict(args.checkpoint))
    data = PairedImages(
        args.split,
        args.data_root,
        limit_per_source=args.limit,
        labels=args.sources,
    )

    output = args.output / args.split
    rows = evaluate(data, methods, output / "gallery", args.gallery)

    with open(output / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["dataset", "filename", "method", *METRICS])
        writer.writeheader()
        writer.writerows(rows)

    report = build_report(rows, list(methods), args.split)
    (output / "report.md").write_text(report, encoding="utf-8")
    (output / "run.json").write_text(
        json.dumps(
            {
                "split": args.split,
                "images": len(data),
                "checkpoints": {n: str(p) for n, p in args.checkpoint},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(report)
    print(f"Gallery columns: {', '.join([*methods, 'reference'])}")
    print(f"Written to {output}")


if __name__ == "__main__":
    main()
