"""Compare two ways of restoring photos larger than the training ones.

direct       the network runs on the large photo
transferred  the network runs at 256x256 and its change is transferred

Uses one of every eight turbid photos of compare_turbidity. The seconds are
per photo.
"""

import sys
import time

import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from vision.src.restoration.color_unet import trained_models
from vision.src.restoration.compare_turbidity import load_photos, match_color
from vision.src.restoration.full_size import restore_full_size
from vision.src.restoration.inference import CNNRestorer

SIZES = ((480, 270), (960, 540), (1920, 1080))


def main(name: str = "unet_tank0") -> None:
    restore = CNNRestorer(model=trained_models()[name]).restore
    ways = {
        "untouched": lambda photo: photo,
        "direct": restore,
        "transferred": lambda photo: restore_full_size(photo, restore),
    }

    print("PSNR in dB against clear water, and seconds per photo")
    print(f"{'size':10}" + "".join(f"{way:>16}" for way in ways))
    for size in SIZES:
        _, turbid, clear = zip(*load_photos(size)[::8])
        row = f"{f'{size[0]}x{size[1]}':10}"
        for way in ways.values():
            start = time.perf_counter()
            restored = [way(photo) for photo in turbid]
            seconds = (time.perf_counter() - start) / len(turbid)
            psnr = np.mean([
                peak_signal_noise_ratio(b, match_color(a, b))
                for a, b in zip(restored, clear)
            ])
            row += f"{psnr:9.1f}{seconds:6.2f}s"
        print(row, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
