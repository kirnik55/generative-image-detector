"""Pair real and generated files by original RAISE identifier."""
import argparse
import csv
import hashlib
import random
import re
from pathlib import Path

SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
IDENTIFIER = re.compile(r"r[0-9a-f]{8}t", re.I)


def index(directory):
    found = {}
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in SUFFIXES:
            continue
        identifiers = set(IDENTIFIER.findall(path.stem.lower()))
        if len(identifiers) != 1:
            raise ValueError(f"Нет однозначного идентификатора RAISE: {path.name}")
        key = identifiers.pop()
        if key in found:
            raise ValueError(f"Повтор {key}. Выберите папку одного источника.")
        found[key] = path.resolve()
    return found


def prepare(real, fake, out, seed, small, large, test):
    if not (0 < small < large and test > 0):
        raise ValueError("Проверьте размеры групп")
    sources = [index(real), index(fake)]
    groups = sorted(sources[0].keys() & sources[1].keys())
    if len(groups) < large + test:
        raise ValueError(f"Полных пар {len(groups)}, требуется {large + test}")
    # Match the scene subset selected by fetch_pairs.py when the full corpus is mounted.
    if len(groups) > large + test:
        random.Random(seed).shuffle(groups)
        groups = sorted(groups[:large + test])
    random.Random(seed).shuffle(groups)
    seen, rows = set(), []
    for i, group in enumerate(groups[:large + test]):
        for label, source in enumerate(sources):
            path = source[group]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"Повтор содержимого: {path.name}")
            seen.add(digest)
            rows.append([group, label, str(path), digest, "test" if i >= large else "train", int(i < small)])
    with out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["group", "label", "path", "sha256", "split", "small"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("real", "fake", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name, value in [("seed", 42), ("small", 16), ("large", 64), ("test", 24)]:
        parser.add_argument("--" + name, type=int, default=value)
    prepare(**vars(parser.parse_args()))

