import hashlib
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
WEIGHTS_URL = "https://files.wolframcdn.com/resourcesystem/content/49c3007b-b041-47fe-b42a-cac2bccbf209"
WEIGHTS_SHA256 = "de689d0d7f85d81f57aec1e87845cf42b1dbb2fe7cb67cd471f5c47e27716530"
GALLERY_URL = "https://phillipi.github.io/pix2pix/images/sat2map1_AtoB/latest_net_G_val/"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, path, checksum=None):
    if path.is_file() and (checksum is None or sha256(path) == checksum):
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            with urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, temp)
            temp.close()
            if checksum is not None and sha256(temporary_path) != checksum:
                raise ValueError(f"Контрольная сумма не совпала для {url}")
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return path


def load_gallery():
    directory = CACHE / "gallery"
    index = download(GALLERY_URL + "index.html", directory / "index.html")
    names = re.findall(r'src="\./images/input/(\d+\.jpg)"', index.read_text(encoding="utf-8"))
    if len(names) != 100 or len(set(names)) != len(names):
        raise ValueError("В галерее ожидается 100 разных проверочных пар.")

    def fetch_pair(name):
        paths = [
            download(GALLERY_URL + f"images/{kind}/{name}", directory / kind / name)
            for kind in ("input", "target")
        ]
        return tuple(paths)

    with ThreadPoolExecutor(max_workers=12) as executor:
        return list(executor.map(fetch_pair, names))
