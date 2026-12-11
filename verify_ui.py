"""Capture the real browser and verify API behaviour after training."""
from pathlib import Path
from io import BytesIO
import base64
import csv
import time

import requests
from PIL import Image
from playwright.sync_api import sync_playwright

url = "http://127.0.0.1:8000"
for _ in range(60):
    try:
        if requests.get(url + "/health", timeout=3).json()["model_ready"]:
            break
    except requests.ConnectionError:
        pass
    time.sleep(1)
else:
    raise RuntimeError("Server unavailable")

for data, expected in [(b"invalid", 422), (b"x" * (8*1024*1024+1), 413)]:
    result = requests.post(url + "/analyze", data=data, timeout=30)
    assert result.status_code == expected, result.status_code

with open("manifest.csv", encoding="utf-8") as file:
    row = next(r for r in csv.DictReader(file) if r["split"]=="test" and r["label"]=="1")
path = Path(row["path"])
print("Browser sample", row["group"])
prediction = requests.post(url + "/analyze",data=path.read_bytes(),timeout=60)
prediction.raise_for_status()
payload = prediction.json()
print(payload["label"], payload["probability"])
assert Image.open(BytesIO(base64.b64decode(payload["heatmap"]))).size == (224,224)
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome",headless=True)
    page = browser.new_page(viewport={"width":960,"height":740})
    page.goto(url)
    page.screenshot(path="results/interface.png",full_page=True)
    page.locator("#file").set_input_files(str(path))
    page.locator("#submit").click()
    page.locator("#result").wait_for(state="visible",timeout=60000)
    assert page.locator("#label").inner_text() == payload["label"]
    page.wait_for_function("document.getElementById('map').naturalWidth > 0")
    page.screenshot(path="results/analysis.png",full_page=True)
    browser.close()

