"""Сравнение Bicubic, SRResNet и SRGAN ×4 на пяти изображениях Set5."""

import argparse
import csv
import math
import os
import tarfile
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn.functional import conv2d

from srgan import SCALE, cached_asset, load_generator, read_rgb, upscale


ARCHIVE = "Set5_HR.tar.gz"
DATA_URL = (
    "https://huggingface.co/datasets/eugenesiow/Set5/resolve/"
    "325646fe7cc8811e312562437885c5c018c74966/data/" + ARCHIVE
)
DATA_SHA256 = "260fc447296333f6c2716bcd65513968c33b666f21a905537ee3330c51a1945b"
NAMES = ("baby", "bird", "butterfly", "head", "woman")
METHODS = ("Bicubic", "SRResNet", "SRGAN")
CROPS = {"bird": (116, 16, 228, 128), "butterfly": (44, 52, 156, 164)}
BICUBIC = Image.Resampling.BICUBIC

coordinates = torch.arange(-5, 6, dtype=torch.float64)
gaussian = torch.exp(-coordinates.square() / (2 * 1.5**2))
gaussian /= gaussian.sum()
SSIM_WINDOW = torch.outer(gaussian, gaussian)[None, None]


def luminance(image: Image.Image) -> torch.Tensor:
    rgb = np.asarray(image, dtype=np.float64) / 255.0
    # BT.601, Y в диапазоне [16/255, 235/255], без округления.
    y = (rgb @ np.array([65.481, 128.553, 24.966]) + 16.0) / 255.0
    return torch.from_numpy(y[SCALE:-SCALE, SCALE:-SCALE])


def quality(reference: torch.Tensor, reconstruction: torch.Tensor) -> tuple[float, float]:
    mse = (reference - reconstruction).square().mean().item()
    psnr = -10 * math.log10(mse) if mse else math.inf

    moments = torch.stack(
        (
            reference,
            reconstruction,
            reference.square(),
            reconstruction.square(),
            reference * reconstruction,
        )
    )
    mx, my, exx, eyy, exy = conv2d(moments[:, None], SSIM_WINDOW)[:, 0]
    vx, vy, cov = exx - mx.square(), eyy - my.square(), exy - mx * my
    c1, c2 = 0.01**2, 0.03**2
    ssim = (2 * mx * my + c1) * (2 * cov + c2)
    ssim /= (mx.square() + my.square() + c1) * (vx + vy + c2)
    return psnr, ssim.mean().item()


def save_comparison(examples: dict[str, list[Image.Image]], path: Path) -> None:
    headers = ("LR (nearest)", *METHODS, "HR")
    patch = 224
    gap, header, caption = 12, 42, 27
    width = gap + len(headers) * (patch + gap)
    height = header + len(examples) * (patch + caption + gap)
    canvas = Image.new("RGB", (width, height), "#f3f5f7")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    for column, name in enumerate(headers):
        x = gap + column * (patch + gap) + patch // 2
        draw.text((x, header // 2), name, anchor="mm", font=font, fill="#182334")

    for row, (name, images) in enumerate(examples.items()):
        y = header + row * (patch + caption + gap)
        for column, image in enumerate(images):
            x = gap + column * (patch + gap)
            crop = image.crop(CROPS[name]).resize((patch, patch), Image.Resampling.NEAREST)
            canvas.paste(crop, (x, y))
        draw.text((gap, y + patch + 6), name, font=font, fill="#182334")
    canvas.save(path)


def evaluate(output_dir: Path) -> None:
    archive_path = cached_asset(ARCHIVE, DATA_URL, DATA_SHA256)
    models = {method: load_generator(method) for method in METHODS[1:]}
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    examples = {}
    with tarfile.open(archive_path, "r:gz") as archive:
        for name in NAMES:
            with archive.extractfile(f"Set5_HR/{name}.png") as stream, Image.open(stream) as source:
                image = read_rgb(source)
            width, height = (length - length % SCALE for length in image.size)
            hr = image.crop((0, 0, width, height))
            lr = hr.resize((width // SCALE, height // SCALE), BICUBIC)
            results = [lr.resize(hr.size, BICUBIC)]
            results.extend(upscale(lr, model) for model in models.values())
            y = luminance(hr)
            scores = [metric for result in results for metric in quality(y, luminance(result))]
            rows.append((name, scores))

            if name in CROPS:
                display_lr = lr.resize(hr.size, Image.Resampling.NEAREST)
                examples[name] = [display_lr, *results, hr]
            if name == "butterfly":
                lr.save(output_dir / "butterfly_lr.png")
                results[-1].save(output_dir / "butterfly_srgan.png")

    rows.append(("mean", [mean(column) for column in zip(*(scores for _, scores in rows))]))
    fields = ["image", *(f"{method}_{metric}" for method in METHODS for metric in ("PSNR", "SSIM"))]
    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for name, scores in rows:
            writer.writerow([name, *(f"{score:.6f}" for score in scores)])
            print(f"{name:9} " + " | ".join(
                f"{method} {psnr:.2f} dB / {ssim:.4f}"
                for method, psnr, ssim in zip(METHODS, scores[::2], scores[1::2])
            ))
    save_comparison(examples, output_dir / "comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "results",
        help="каталог для CSV, изображения сравнения и пары LR/SR",
    )
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    evaluate(args.output_dir)


if __name__ == "__main__":
    main()
