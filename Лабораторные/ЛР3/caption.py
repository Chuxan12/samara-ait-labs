import argparse
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from transformers import BlipForConditionalGeneration, BlipProcessor


CACHE = Path(__file__).resolve().parent / ".cache"
MODEL = "Salesforce/blip-image-captioning-base"
REVISION = "82a37760796d32b1411fe092ab5d4e227313294b"
CONFIG_FILES = (
    "config.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)


def load_image(path):
    with Image.open(path) as source:
        if source.format not in {"PNG", "BMP", "JPEG"}:
            raise ValueError("Поддерживаются изображения PNG, BMP и JPEG.")
        image = ImageOps.exif_transpose(source)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, "white")
            canvas.paste(rgba, mask=rgba.getchannel("A"))
            return canvas
        return image.convert("RGB")


class Captioner:
    def __init__(self):
        torch.set_num_threads(4)
        options = {"revision": REVISION, "cache_dir": CACHE / "huggingface", "token": False}
        for filename in CONFIG_FILES:
            hf_hub_download(MODEL, filename, **options)
        model_dir = Path(hf_hub_download(MODEL, "pytorch_model.bin", **options)).parent
        self.processor = BlipProcessor.from_pretrained(model_dir, use_fast=False)
        self.model = BlipForConditionalGeneration.from_pretrained(
            model_dir, use_safetensors=False
        ).eval()

    @torch.inference_mode()
    def describe(self, images):
        pixels = self.processor(images=images, return_tensors="pt").pixel_values
        sequences = self.model.generate(
            pixel_values=pixels,
            num_beams=3,
            max_new_tokens=32,
            min_new_tokens=3,
            do_sample=False,
        )
        return [
            caption.strip()
            for caption in self.processor.batch_decode(sequences, skip_special_tokens=True)
        ]


def main():
    parser = argparse.ArgumentParser(description="Сгенерировать английское описание изображения.")
    parser.add_argument("image", type=Path, help="входное изображение PNG, BMP или JPEG")
    parser.add_argument("-o", "--output", type=Path, help="записать описание в текстовый файл UTF-8")
    args = parser.parse_args()

    try:
        if args.output is not None and args.output.resolve() == args.image.resolve():
            raise ValueError("Путь вывода должен отличаться от пути входного изображения.")
        image = load_image(args.image)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    caption = Captioner().describe([image])[0]
    if args.output is None:
        print(caption)
    else:
        try:
            args.output.write_text(caption + "\n", encoding="utf-8")
        except OSError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
