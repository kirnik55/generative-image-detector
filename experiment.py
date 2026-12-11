import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
from model import network, prepare

SEED = 42


def load_manifest(path):
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    seen = set()
    groups = {}
    for row in rows:
        digest = hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest()
        if digest != row["sha256"] or digest in seen:
            raise ValueError("Содержимое манифеста изменено или дублировано")
        seen.add(digest)
        group = row["group"]
        membership = (row["split"], row["small"])
        if groups.setdefault(group, membership) != membership:
            raise ValueError("Одна сцена входит в разные подвыборки")
    return rows


def extract(model, rows, device):
    features = []
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = []
            for row in rows[start:start+8]:
                with Image.open(row["path"]) as image:
                    batch.append(prepare(image)[1])
            maps = model.features(torch.stack(batch).to(device))
            features.append(model.avgpool(maps).flatten(1).cpu())
    return torch.cat(features)


def scores(y, probability):
    predicted = probability >= 0.5
    return dict(Accuracy=accuracy_score(y, predicted), Precision=precision_score(y, predicted, zero_division=0),
                Recall=recall_score(y, predicted, zero_division=0), F1=f1_score(y, predicted, zero_division=0),
                ROC_AUC=roc_auc_score(y, probability))


def run(manifest, out, epochs):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    rows = load_manifest(manifest)
    model = network(pretrained=True)
    x = extract(model, rows, "cpu")
    labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.float32)
    test = [i for i, row in enumerate(rows) if row["split"] == "test"]
    config = dict(seed=SEED, epochs=epochs, lr=0.005, threshold=0.5, optimizer="AdamW", weight_decay=0.01,
                  device="cpu", cpu=platform.processor(), platform=platform.platform(), torch=str(torch.__version__),
                  torchvision=str(torchvision.__version__), manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    (out/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary = {}
    for name in ("small", "large"):
        train = [i for i, r in enumerate(rows) if r["split"] == "train" and (name == "large" or r["small"] == "1")]
        torch.manual_seed(SEED)
        model.classifier.reset_parameters()
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=config["lr"])
        with (out/f"loss_{name}.csv").open("w", newline="") as file:
            log = csv.writer(file)
            log.writerow(["epoch", "loss"])
            for epoch in range(epochs):
                optimizer.zero_grad()
                logits = model.classifier(x[train]).flatten()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels[train])
                loss.backward()
                optimizer.step()
                log.writerow([epoch+1, loss.item()])
        torch.save(model.state_dict(), out/f"{name}.pt")
        with torch.no_grad():
            probability = model.classifier(x[test]).flatten().sigmoid().numpy()
        y = labels[test].numpy()
        summary[name] = scores(y, probability)
        with (out/f"test_{name}.csv").open("w", newline="") as file:
            pred = csv.writer(file)
            pred.writerow(["group","sha256","label","probability"])
            for i, p in zip(test, probability):
                pred.writerow([rows[i]["group"], rows[i]["sha256"], rows[i]["label"], float(p)])
        matrix = confusion_matrix(y, probability >= .5, labels=[0, 1])
        display = ConfusionMatrixDisplay(matrix, display_labels=["Фото","Синтез"])
        display.plot(cmap="Blues", colorbar=False)
        display.ax_.set(xlabel="Прогноз", ylabel="Истинный класс", title=f"Обучение на {len(train)} изображениях")
        plt.tight_layout()
        plt.savefig(out/f"matrix_{name}.png", dpi=180)
        plt.close()
    (out/"metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    keys = list(summary["small"])
    axis = np.arange(len(keys))
    for name, delta, caption in [("small", -.19, "Малая выборка"), ("large", .19, "Большая выборка")]:
        plt.bar(axis+delta, [summary[name][k] for k in keys], width=.38, label=caption)
    plt.xticks(axis, keys)
    plt.ylim(0, 1.15)
    plt.ylabel("Значение метрики")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out/"metrics.png", dpi=180)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Число эпох должно быть положительным")
    run(**vars(args))

