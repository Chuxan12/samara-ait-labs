"""Увеличение разрешения изображения в 4 раза генератором SRGAN."""

import argparse
import hashlib
import os
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn


SCALE = 4
TILE = 128
# Поля в пикселях LR покрывают радиус рецептивного поля генератора.
HALO = 48
FORMATS = {"PNG", "BMP", "JPEG"}
CACHE = Path(__file__).resolve().parent / ".cache"
WEIGHTS_URL = (
    "https://huggingface.co/ChangyuLiu/SRGAN-PyTorch/resolve/"
    "860a4ec1a2529f0c6a85c6dc1cd26fd87f0a8303/"
)
WEIGHTS = {
    "SRGAN": (
        "SRGAN_x4-ImageNet.pth.tar",
        "eff3fca99e2d6fce2164e722c0fd1a53b0f89bdf0cba72eeeaf0190ef6194bdf",
    ),
    "SRResNet": (
        "SRResNet_x4-ImageNet.pth.tar",
        "097457419b945fe91d53b86950e4564b5cf4bf813e507a68747f6219491caa75",
    ),
}


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.layers(features)


class Generator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        channels = 64
        self.entry = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=9, padding=4),
            nn.PReLU(),
        )
        self.residual = nn.Sequential(*(ResidualBlock(channels) for _ in range(16)))
        self.fusion = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.upscale = nn.Sequential(
            *(
                nn.Sequential(
                    nn.Conv2d(channels, channels * 4, kernel_size=3, padding=1),
                    nn.PixelShuffle(2),
                    nn.PReLU(),
                )
                for _ in range(2)
            )
        )
        self.output = nn.Conv2d(channels, 3, kernel_size=9, padding=4)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        shallow = self.entry(image)
        deep = self.fusion(self.residual(shallow))
        return self.output(self.upscale(shallow + deep)).clamp(0, 1)


def cached_asset(filename: str, url: str, digest: str) -> Path:
    path = CACHE / filename
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path

    print(f"Загрузка {filename}…", flush=True)
    # Уникальный запрос позволяет получить свежую подписанную ссылку от CDN.
    with urlopen(f"{url}?download=true&ts={time.time_ns()}", timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Контрольная сумма SHA-256 для {filename} не совпала.")

    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def load_generator(method: str = "SRGAN") -> Generator:
    filename, digest = WEIGHTS[method]
    path = cached_asset(filename, WEIGHTS_URL + filename, digest)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    prefixes = {
        "conv1": "entry",
        "trunk": "residual",
        "conv2": "fusion",
        "upsampling": "upscale",
        "conv3": "output",
    }
    state = {}
    for key, value in checkpoint["state_dict"].items():
        root, layers = key.removeprefix("_orig_mod.").split(".", 1)
        layers = layers.replace(".rcb.", ".layers.").replace(".upsample_block.", ".")
        state[f"{prefixes[root]}.{layers}"] = value

    model = Generator()
    model.load_state_dict(state)
    return model.eval()


def read_rgb(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        image = Image.alpha_composite(background, rgba)
    return image.convert("RGB")


@torch.inference_mode()
def upscale(image: Image.Image, model: Generator) -> Image.Image:
    width, height = image.size
    result = Image.new("RGB", (width * SCALE, height * SCALE))
    for top in range(0, height, TILE):
        for left in range(0, width, TILE):
            bottom, right = min(top + TILE, height), min(left + TILE, width)
            context_left, context_top = max(left - HALO, 0), max(top - HALO, 0)
            context_right = min(right + HALO, width)
            context_bottom = min(bottom + HALO, height)
            patch = image.crop((context_left, context_top, context_right, context_bottom))
            pixels = np.array(patch, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
            prediction = model(tensor)[0]

            x = (left - context_left) * SCALE
            y = (top - context_top) * SCALE
            center = prediction[:, y : y + (bottom - top) * SCALE, x : x + (right - left) * SCALE]
            restored = center.mul(255).round().byte().permute(1, 2, 0).numpy()
            result.paste(Image.fromarray(restored), (left * SCALE, top * SCALE))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Увеличение разрешения с помощью SRGAN ×4.")
    parser.add_argument("input", type=Path, help="входное изображение PNG, BMP или JPEG")
    parser.add_argument("output", type=Path, help="путь для результата PNG, BMP или JPEG")
    args = parser.parse_args()
    try:
        if args.output.suffix.lower() not in {".png", ".bmp", ".jpg", ".jpeg"}:
            raise ValueError("Укажите расширение результата .png, .bmp, .jpg или .jpeg.")
        if args.output.exists() and args.input.samefile(args.output):
            raise ValueError("Укажите отдельный файл для результата.")
        with Image.open(args.input) as source:
            if source.format not in FORMATS:
                raise ValueError("Поддерживаются входные изображения PNG, BMP и JPEG.")
            image = read_rgb(source)
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        result = upscale(image, load_generator())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.save(args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{image.width}×{image.height} → {result.width}×{result.height} · {args.output}")


if __name__ == "__main__":
    main()
