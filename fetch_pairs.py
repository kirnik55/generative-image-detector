"""Retrieve only matched pairs from the public Kaggle collections."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import shutil
import time
import zipfile

import kagglehub
import requests
from PIL import Image
from prepare import IDENTIFIER, SUFFIXES

REAL = "ngovanphuong2604/synthbuster-real-raise-part"
FAKE = "erengencturk/synthbuster"


def catalog(dataset):
    params = {"pageSize": 1000}
    files = {}
    while True:
        response = requests.get(f"https://www.kaggle.com/api/v1/datasets/list/{dataset}",
                                params=params, timeout=60)
        response.raise_for_status()
        data = response.json()
        for row in data["datasetFiles"]:
            path = Path(row["name"])
            if path.suffix.lower() not in SUFFIXES:
                continue
            if dataset == FAKE and path.parent.name != "dalle2":
                continue
            match = IDENTIFIER.search(path.stem.lower())
            if not match:
                raise ValueError(f"Unknown scene ID: {path.name}")
            key = match.group()
            if key in files:
                raise ValueError(f"Multiple files for {key}")
            files[key] = row["name"]
        if not data.get("nextPageToken") or len(files) >= 1000:
            break
        params["pageToken"] = data["nextPageToken"]
    print(dataset, len(files), "scenes", flush=True)
    return files


def download(item):
    dataset, remote, destination = item
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            path = Path(kagglehub.dataset_download(dataset + "/versions/1", path=remote))
            if zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as archive:
                    names = [name for name in archive.namelist() if Path(name).name == destination.name]
                    if len(names) != 1:
                        raise ValueError("Unexpected archive")
                    destination.write_bytes(archive.read(names[0]))
            else:
                shutil.copyfile(path, destination)
            with Image.open(destination) as image:
                image.verify()
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    real, fake = catalog(REAL), catalog(FAKE)
    groups = sorted(real.keys() & fake.keys())
    if len(groups) < 88:
        raise ValueError(f"Only {len(groups)} pairs")
    random.Random(42).shuffle(groups)
    tasks = []
    for group in groups[:88]:
        for source, mapping, category in ((REAL, real, "real"), (FAKE, fake, "fake")):
            remote = mapping[group]
            tasks.append((source, remote, Path("data", category, Path(remote).name)))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, _ in enumerate(pool.map(download, tasks), 1):
            if i % 16 == 0:
                print(i, "files verified", flush=True)

