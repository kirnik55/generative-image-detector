"""Re-evaluate saved weights directly from independent images, including Grad-CAM."""
import argparse
import json
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from experiment import load_manifest, scores
from model import network, prepare, classify


def check(manifest, directory):
    rows = [r for r in load_manifest(manifest) if r["split"]=="test"]
    expected = json.loads((directory/"metrics.json").read_text())
    for name in ("small","large"):
        model = network()
        model.load_state_dict(torch.load(directory/f"{name}.pt",map_location="cpu",weights_only=True))
        probabilities = []
        for r in rows:
            with Image.open(r["path"]) as im:
                _, x = prepare(im)
            p, cam = classify(model, x)
            if not np.isfinite(cam).all() or cam.shape != (7,7) or not 0 <= p <= 1:
                raise ValueError("Некорректный выход модели")
            probabilities.append(p)
        actual = scores(np.array([int(r["label"]) for r in rows]), np.array(probabilities))
        for key in actual:
            if not np.isclose(actual[key],expected[name][key],atol=1e-6):
                raise ValueError(f"{name}: расхождение {key}")
        print(name, actual)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=Path("results"))
    args=parser.parse_args()
    check(args.manifest,args.out)

