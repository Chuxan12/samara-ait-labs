import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn.functional import conv2d

from assets import ROOT, load_gallery
from pix2pix import SIZE, generate_map, load_generator, read_rgb


LOW_SIZE = 64
EXAMPLES = ("1", "1003", "535", "775")


def gaussian_window():
    offsets = torch.arange(-5, 6, dtype=torch.float32)
    weights = torch.exp(-0.5 * (offsets / 1.5).square())
    weights /= weights.sum()
    return (weights[:, None] * weights[None, :]).expand(3, 1, -1, -1).contiguous()


def rgb_tensor(image):
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)


def measure(prediction, target, window):
    predicted = rgb_tensor(prediction)
    difference = predicted - target
    mae = difference.abs().mean().item() * 255
    psnr = (-10 * difference.square().mean().log10()).item()

    moments = torch.stack((predicted, target, predicted.square(), target.square(), predicted * target))
    mean_pred, mean_target, moment_pred, moment_target, moment_cross = conv2d(moments, window, groups=3)
    variance_pred = (moment_pred - mean_pred.square()).clamp_min(0)
    variance_target = (moment_target - mean_target.square()).clamp_min(0)
    covariance = moment_cross - mean_pred * mean_target
    c1, c2 = 0.01**2, 0.03**2
    luminance = (2 * mean_pred * mean_target + c1) / (mean_pred.square() + mean_target.square() + c1)
    structure = (2 * covariance + c2) / (variance_pred + variance_target + c2)
    return mae, psnr, (luminance * structure).mean().item()


def save_comparison(examples, output):
    labels = ("Input (64 px)", "pix2pix (64 px)", "pix2pix (256 px)", "Reference map")
    tile, margin, gap, row_label, header = 218, 16, 8, 56, 36
    width = 2 * margin + row_label + len(labels) * tile + (len(labels) - 1) * gap
    height = header + len(EXAMPLES) * (tile + gap) - gap + margin
    canvas = Image.new("RGB", (width, height), "#eef1f4")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for column, label in enumerate(labels):
        x = margin + row_label + column * (tile + gap)
        draw.text((x, header // 2), label, fill="#16232b", font=font, anchor="lm")

    for row, name in enumerate(EXAMPLES):
        y = header + row * (tile + gap)
        draw.text((margin, y + tile // 2), f"#{name}", fill="#16232b", font=font, anchor="lm")
        for column, panel in enumerate(examples[name]):
            x = margin + row_label + column * (tile + gap)
            resampling = Image.Resampling.NEAREST if column == 0 else Image.Resampling.LANCZOS
            canvas.paste(panel.resize((tile, tile), resampling), (x, y))
    canvas.save(output / "comparison.png")


def evaluate(pairs, output):
    model = load_generator()
    window = gaussian_window()
    rows, examples = [], {}
    for index, (source_path, target_path) in enumerate(pairs, start=1):
        source = read_rgb(source_path).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
        reference = read_rgb(target_path).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
        low = source.resize((LOW_SIZE, LOW_SIZE), Image.Resampling.BOX)
        prediction_low = generate_map(model, low)
        prediction_full = generate_map(model, source)

        target = rgb_tensor(reference)
        name = source_path.stem
        for resolution, prediction in ((LOW_SIZE, prediction_low), (SIZE, prediction_full)):
            rows.append((name, resolution, *measure(prediction, target, window)))
        if name in EXAMPLES:
            examples[name] = (low, prediction_low, prediction_full, reference)
        if index % 20 == 0:
            print(f"Обработано пар: {index}/{len(pairs)}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("tile_id", "input_px", "mae_rgb", "psnr_rgb_db", "ssim_rgb"))
        for name, resolution, *scores in rows:
            writer.writerow((name, resolution, *(f"{score:.8f}" for score in scores)))

    save_comparison(examples, output)
    low, prediction, _, _ = examples[EXAMPLES[0]]
    low.save(output / "example_input_64.png")
    prediction.save(output / "example_map.png")
    for resolution in (LOW_SIZE, SIZE):
        scores = [row[2:] for row in rows if row[1] == resolution]
        mae, psnr, ssim = map(mean, zip(*scores))
        print(f"{resolution}×{resolution}: MAE {mae:.2f}, PSNR {psnr:.2f} дБ, SSIM {ssim:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Оценка pix2pix на 100 проверочных парах Berkeley Maps.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    try:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        evaluate(load_gallery(), args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
