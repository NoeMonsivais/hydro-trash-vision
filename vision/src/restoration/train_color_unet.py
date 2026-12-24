"""
Training script for the second round of restoration experiments.

Run from the repository root:

    python -m vision.src.restoration.train_color_unet --data-root DIR --smoke
    python -m vision.src.restoration.train_color_unet --data-root DIR

Differences from train_restoration.py, which is kept as the record of the
first experiment:
- Balanced sampling. UIEB is only 7% of the training pairs, so uniform
  sampling almost ignores it; here it gets 40% of every batch on average.
- Geometric augmentation, L1 + SSIM loss, cosine schedule with warmup and an
  exponential moving average (EMA) of the weights.
- Length measured in steps, and resumable, because cloud sessions expire.

--model simple_cnn trains the original network with this same recipe. That
control run separates the effect of the recipe from that of the architecture.

--sources UIEB leaves EUVP out. EUVP references are not real clean photos and
many keep a blue cast, so mixing them in may teach the network to add blue.
The test split is never read here.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from vision.src.restoration.losses import RestorationLoss
from vision.src.restoration.models import ARCHITECTURES, build_model
from vision.src.restoration.paired_data import PairedImages, augment_pair

VISION_ROOT = Path(__file__).resolve().parents[2]

SOURCE_WEIGHTS = {
    "UIEB": 0.4,
    "EUVP-underwater_imagenet": 0.2,
    "EUVP-underwater_scenes": 0.2,
    "EUVP-underwater_dark": 0.2,
}
EMA_DECAY = 0.999
GRADIENT_CLIP = 1.0


def sample_batch(
    groups: dict[str, np.ndarray],
    batch_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw a source by weight for each slot, then an image from that source."""
    labels = list(groups)
    weights = np.array([SOURCE_WEIGHTS[label] for label in labels])
    chosen = rng.choice(len(labels), size=batch_size, p=weights / weights.sum())
    return np.array([rng.choice(groups[labels[c]]) for c in chosen])


def learning_rate(step: int, total: int, peak: float) -> float:
    """Linear warmup over 2% of training, then cosine decay to 1% of peak."""
    warmup = max(1, total // 50)
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, step: int) -> None:
    """Move the averaged weights toward the current ones.

    The decay grows during the first steps, so the average does not stay
    anchored to the random initialization.
    """
    decay = min(EMA_DECAY, (1 + step) / (10 + step))
    for averaged, current in zip(ema.parameters(), model.parameters()):
        averaged.lerp_(current, 1 - decay)
    for averaged, current in zip(ema.buffers(), model.buffers()):
        averaged.copy_(current)


@torch.no_grad()
def validate(
    model: nn.Module,
    data: PairedImages,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    """Mean per-image PSNR of each source, plus their unweighted mean."""
    model.eval()
    scores = []
    for start in range(0, len(data), batch_size):
        indices = np.arange(start, min(start + batch_size, len(data)))
        degraded, reference = data.batch(indices, device)
        restored = model(degraded).clamp(0, 1)
        mse = ((restored - reference) ** 2).mean(dim=(1, 2, 3))
        scores.append((-10 * torch.log10(mse.clamp_min(1e-10))).cpu())

    psnr = torch.cat(scores).numpy()
    result = {
        label: float(psnr[indices].mean())
        for label, indices in data.indices_by_source().items()
    }
    result["mean"] = float(np.mean(list(result.values())))
    return result


def train(args: argparse.Namespace) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    torch.manual_seed(args.seed)

    limit = 8 if args.smoke else None
    print(f"Device: {device}. Loading images into memory...", flush=True)
    start = time.time()
    train_data, val_data = (
        PairedImages(split, args.data_root, limit_per_source=limit,
                     labels=args.sources)
        for split in ("train", "val")
    )
    groups = train_data.indices_by_source()
    print(
        f"train={len(train_data)} val={len(val_data)} "
        f"({time.time() - start:.0f}s)",
        flush=True,
    )

    model = build_model(args.model).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    criterion = RestorationLoss(args.ssim_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    mix = "all" if len(args.sources) == len(SOURCE_WEIGHTS) else "-".join(
        label.removeprefix("EUVP-underwater_").lower() for label in args.sources
    )
    run_dir = args.output / f"{args.model}_{mix}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"

    # Everything that changes the result; a resumed run must match it.
    config = {
        "model": args.model,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "ssim_weight": args.ssim_weight,
        "seed": args.seed,
        "source_weights": {k: SOURCE_WEIGHTS[k] for k in args.sources},
        "smoke": args.smoke,
    }
    history: list[dict] = []
    first_step, best_score = 0, -math.inf

    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        if state["config"] != config:
            raise ValueError(
                f"{last_path} was written with other settings: {state['config']}"
            )
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        first_step, best_score = state["step"], state["best_score"]
        print(f"Resuming from step {first_step}", flush=True)
    elif last_path.exists():
        raise FileExistsError(
            f"{run_dir} already holds a run. Use --resume or another --output"
        )

    running, start = 0.0, time.time()
    for step in range(first_step, args.steps):
        # Seeding by step makes a resumed run draw the same batches as an
        # uninterrupted one.
        rng = np.random.default_rng((args.seed, step))
        degraded, reference = train_data.batch(
            sample_batch(groups, args.batch_size, rng), device
        )
        degraded, reference = augment_pair(degraded, reference, rng)

        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, args.steps, args.lr)

        model.train()
        with torch.autocast(device.type, enabled=use_amp):
            restored = model(degraded)
        loss = criterion(restored.float(), reference)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        scaler.step(optimizer)
        scaler.update()
        update_ema(ema, model, step)
        running += loss.item()

        done = step + 1
        if done % args.val_every and done != args.steps:
            continue

        scores = validate(ema, val_data, device, args.batch_size)
        if not math.isfinite(running):
            raise RuntimeError(f"Loss is not finite at step {done}")

        steps_since = (done - first_step) % args.val_every or args.val_every
        history.append(
            {"step": done, "loss": running / steps_since, "val_psnr": scores}
        )
        running = 0.0

        remaining = (time.time() - start) / (done - first_step)
        remaining *= (args.steps - done) / 60
        detail = "  ".join(
            f"{label.removeprefix('EUVP-underwater_')}={value:.2f}"
            for label, value in scores.items()
        )
        print(
            f"step {done}/{args.steps}  loss={history[-1]['loss']:.4f}  "
            f"PSNR {detail}  remaining={remaining:.0f} min",
            flush=True,
        )

        if scores["mean"] > best_score:
            best_score = scores["mean"]
            torch.save(
                {
                    "architecture": args.model,
                    "state_dict": ema.state_dict(),
                    "step": done,
                    "val_psnr": scores,
                    "config": config,
                },
                best_path,
            )

        # Written to a temporary name first: a session that dies while saving
        # must not leave a truncated last.pt.
        temporary = last_path.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "step": done,
                "best_score": best_score,
                "config": config,
            },
            temporary,
        )
        temporary.replace(last_path)
        (run_dir / "history.json").write_text(
            json.dumps({"config": config, "history": history}, indent=2),
            encoding="utf-8",
        )

    print(f"Best validation PSNR (mean of sources): {best_score:.2f} dB")
    print(f"Checkpoint: {best_path}")
    return best_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--data-root",
        type=Path,
        default=VISION_ROOT / "data" / "public_datasets",
        help="any folder that contains UIEB and EUVP",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=VISION_ROOT / "checkpoints" / "restoration_v2",
    )
    parser.add_argument(
        "--model", choices=sorted(ARCHITECTURES), default="color_unet"
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=list(SOURCE_WEIGHTS),
        default=list(SOURCE_WEIGHTS),
    )
    parser.add_argument("--steps", type=int, default=40_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ssim-weight", type=float, default=0.2)
    parser.add_argument("--val-every", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--smoke", action="store_true", help="20 steps on a few images"
    )
    args = parser.parse_args(argv)

    if args.smoke:
        args.steps, args.val_every, args.batch_size = 20, 10, 4
        args.output = args.output / "smoke"
    return args


if __name__ == "__main__":
    train(parse_args())
