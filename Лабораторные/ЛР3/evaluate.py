import argparse
import csv
import json
from itertools import batched, zip_longest
from pathlib import Path

from PIL import Image
from sacrebleu.metrics import BLEU, CHRF

from assets import prepare_sample
from caption import Captioner, load_image


RESOLUTIONS = (64, 128, None)


def image_at_resolution(image, resolution):
    if resolution is None:
        return image
    reduced = image.copy()
    reduced.thumbnail((resolution, resolution), Image.Resampling.LANCZOS)
    return reduced


def evaluate(sample, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    captioner = Captioner()
    references = list(zip_longest(*(captions for _, captions in sample)))
    predictions = {resolution: [] for resolution in RESOLUTIONS}
    rows = []

    for batch_index, batch in enumerate(batched(sample, 4)):
        originals = [load_image(path) for path, _ in batch]
        for resolution in RESOLUTIONS:
            images = [image_at_resolution(image, resolution) for image in originals]
            descriptions = captioner.describe(images)
            predictions[resolution].extend(descriptions)
            for (path, captions), original, image, description in zip(
                batch, originals, images, descriptions, strict=True
            ):
                rows.append((
                    path.name, resolution or "original", *original.size, *image.size, description,
                    json.dumps(captions, ensure_ascii=False),
                ))
                if batch_index == 0 and resolution == 64:
                    image.save(output_dir / f"{path.stem}_64.png")
        print(f"Обработано {len(predictions[64])} из {len(sample)} снимков", flush=True)

    with (output_dir / "captions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow((
            "filename", "resolution", "original_width", "original_height",
            "input_width", "input_height", "caption", "references",
        ))
        writer.writerows(sorted(rows, key=lambda row: row[0]))

    bleu = BLEU(lowercase=True, tokenize="13a")
    chrf = CHRF(lowercase=True)
    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("resolution", "images", "bleu_4", "chrf"))
        for resolution, captions in predictions.items():
            writer.writerow((
                resolution or "original", len(captions),
                f"{bleu.corpus_score(captions, references).score:.4f}",
                f"{chrf.corpus_score(captions, references).score:.4f}",
            ))


def main():
    parser = argparse.ArgumentParser(description="Оценить подписи BLIP на выборке VizWiz-Captions.")
    parser.add_argument("--images-zip", type=Path, help="локальный архив снимков val.zip")
    parser.add_argument("--annotations-zip", type=Path, help="локальный архив аннотаций")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    sample = prepare_sample(args.images_zip, args.annotations_zip)
    evaluate(sample, args.output_dir)


if __name__ == "__main__":
    main()
