import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

from remotezip import RemoteZip


CACHE = Path(__file__).resolve().parent / ".cache"
ANNOTATIONS_URL = (
    "https://drive.usercontent.google.com/download?id=1YODzc6H-OoKGyeA0ZrmXUbmU1jd64pTH"
    "&export=download&confirm=t"
)
IMAGES_URL = "https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip"
SAMPLE_SIZE = 64
SEED = 42


def store(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_sample(annotations_zip):
    with ZipFile(annotations_zip) as archive:
        [validation_file] = [name for name in archive.namelist() if Path(name).name == "val.json"]
        data = json.loads(archive.read(validation_file))

    captions = defaultdict(list)
    for annotation in data["annotations"]:
        if not annotation["is_rejected"] and not annotation["is_precanned"]:
            caption = annotation["caption"].strip()
            if caption:
                captions[annotation["image_id"]].append(caption)

    eligible = sorted(
        (image["file_name"], captions[image["id"]])
        for image in data["images"]
        if captions.get(image["id"])
    )
    sample = sorted(random.Random(SEED).sample(eligible, SAMPLE_SIZE))
    if any(Path(name).name != name or Path(name).suffix.lower() != ".jpg" for name, _ in sample):
        raise ValueError("В аннотациях ожидаются имена файлов JPEG без пути.")
    return sample


def extract(archive, names, directory):
    with archive:
        entries = {Path(entry.filename).name: entry for entry in archive.infolist()}
        for name in names:
            if not (directory / name).is_file():
                store(directory / name, archive.read(entries[name]))


def prepare_sample(images_zip, annotations_zip):
    if annotations_zip is None:
        annotations_zip = CACHE / "annotations.zip"
        if not annotations_zip.is_file():
            with urlopen(ANNOTATIONS_URL, timeout=60) as response:
                store(annotations_zip, response.read())

    sample = load_sample(annotations_zip)
    directory = CACHE / "vizwiz-val"
    missing = [name for name, _ in sample if not (directory / name).is_file()]
    if missing:
        if images_zip is not None:
            extract(ZipFile(images_zip), missing, directory)
        else:
            def fetch(names):
                extract(RemoteZip(IMAGES_URL, timeout=60), names, directory)

            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(fetch, batched(missing, 8)))
    return [(directory / name, references) for name, references in sample]
