import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from assets import CACHE, WEIGHTS_SHA256, WEIGHTS_URL, download


SIZE = 256


class Generator(nn.Module):
    """U-Net generator from the published Wolfram pix2pix checkpoint."""

    def __init__(self):
        super().__init__()
        channels = (3, 64, 128, 256, 512, 512, 512, 512, 512)
        self.encoder = nn.ModuleList()
        for level, (in_channels, out_channels) in enumerate(zip(channels, channels[1:])):
            layers = []
            if level > 0:
                layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1))
            if 0 < level < 7:
                layers.append(nn.InstanceNorm2d(out_channels, eps=0.001, affine=True))
            self.encoder.append(nn.Sequential(*layers))

        self.decoder = nn.ModuleList()
        outputs = channels[-2::-1]
        in_channels = channels[-1]
        for out_channels in outputs:
            layers = [nn.ReLU(), nn.ConvTranspose2d(in_channels, out_channels, 4, stride=2, padding=1)]
            if out_channels == 3:
                layers.append(nn.Tanh())
            else:
                layers.append(nn.InstanceNorm2d(out_channels, eps=0.001, affine=True))
            self.decoder.append(nn.Sequential(*layers))
            in_channels = out_channels * 2

    def forward(self, pixels):
        features = pixels.mul(2).sub(1)
        skips = []
        for block in self.encoder:
            features = block(features)
            skips.append(features)

        for block, skip in zip(self.decoder[:-1], reversed(skips[:-1])):
            features = torch.cat((block(features), skip), dim=1)
        return self.decoder[-1](features).add(1).mul(0.5)


def load_generator():
    path = download(WEIGHTS_URL, CACHE / "pix2pix.wlnet", WEIGHTS_SHA256)
    model = Generator().eval()
    with h5py.File(path, "r") as checkpoint, torch.no_grad():
        # The pinned file stores convolution weights/biases and then any
        # normalization scaling/biases, in encoder and decoder order.
        arrays = checkpoint["Arrays"]
        for number, (name, parameter) in enumerate(model.named_parameters(), start=1):
            array = torch.from_numpy(arrays[str(number)][...])
            if array.shape != parameter.shape:
                raise ValueError(f"Неверный размер весов слоя {name}: {tuple(array.shape)}")
            parameter.copy_(array)
    return model


def read_rgb(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.has_transparency_data:
            rgba = image.convert("RGBA")
            white = Image.new("RGBA", rgba.size, "white")
            return Image.alpha_composite(white, rgba).convert("RGB")
        return image.convert("RGB")


@torch.inference_mode()
def generate_map(model, image):
    width, height = image.size
    scale = SIZE / max(width, height)
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (SIZE - width) // 2, (SIZE - height) // 2
    image = image.resize((width, height), Image.Resampling.BICUBIC)
    padding = ((top, SIZE - height - top), (left, SIZE - width - left), (0, 0))
    padded = np.pad(np.asarray(image), padding, mode="edge")
    tensor = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    prediction = model(tensor)[0, :, top:top + height, left:left + width]
    pixels = prediction.permute(1, 2, 0).mul(255).round().clamp_(0, 255).to(torch.uint8)
    return Image.fromarray(pixels.numpy())


def main():
    parser = argparse.ArgumentParser(description="Генерация карты по спутниковому снимку с помощью pix2pix.")
    parser.add_argument("input", type=Path, help="Входной снимок PNG, BMP или JPEG")
    parser.add_argument("output", type=Path, help="Путь для сохранения карты PNG, BMP или JPEG")
    args = parser.parse_args()

    extension = args.output.suffix.lower()
    if extension not in {".png", ".bmp", ".jpg", ".jpeg"}:
        parser.error("Укажите расширение .png, .bmp, .jpg или .jpeg для результата.")
    try:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        image = read_rgb(args.input)
        result = generate_map(load_generator(), image)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_options = {"quality": 95, "subsampling": 0} if extension in {".jpg", ".jpeg"} else {}
        result.save(args.output, **save_options)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(f"{args.output} ({result.width}×{result.height})")


if __name__ == "__main__":
    main()
