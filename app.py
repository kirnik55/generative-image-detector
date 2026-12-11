import base64
from io import BytesIO
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from model import LIMIT_BYTES, classify, decode, network, overlay

root = Path(__file__).resolve().parent
app = FastAPI(title="Анализ происхождения изображения")
weights = root / "results" / "large.pt"
model = None
if weights.is_file():
    model = network()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
gate = Lock()


@app.get("/")
def interface():
    return FileResponse(root / "index.html")


@app.get("/health")
def health():
    return {"model_ready": model is not None}


def analyze(data):
    try:
        preview, x = decode(data)
    except (ValueError, OSError, SyntaxError, UnidentifiedImageError, Image.DecompressionBombError):
        raise HTTPException(422, "Требуется исправный одиночный JPEG или PNG до 24 Мп")
    if model is None:
        raise HTTPException(503, "Требуются обученные веса results/large.pt")
    probability, cam = classify(model, x)
    output = BytesIO()
    overlay(preview, cam).save(output, "PNG")
    return {"label": "Сгенерировано" if probability >= .5 else "Фотография",
            "probability": probability, "heatmap": base64.b64encode(output.getvalue()).decode("ascii")}


@app.post("/analyze")
async def predict(request: Request):
    if not gate.acquire(blocking=False):
        raise HTTPException(429, "Анализ уже выполняется")
    try:
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > LIMIT_BYTES:
                raise HTTPException(413, "Файл превышает 8 МиБ")
            data.extend(chunk)
        return await run_in_threadpool(analyze, data)
    finally:
        gate.release()

