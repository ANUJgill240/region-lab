"""Loopback inference with bounded, in-memory monitoring."""
import json
import time
from collections import Counter, deque
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent
sample = json.loads((ROOT / "sample.json").read_text())
app = FastAPI(title="region-lab", version="1.0")
bundle = joblib.load(ROOT / "model.joblib")
lock = Lock()
counts = Counter()
latencies = deque(maxlen=500)
flags = deque(maxlen=100)


def outside(row, bounds):
    return bool(np.any((row < bounds[0]) | (row > bounds[1])))


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True,
                              json_schema_extra={"examples": [sample]})
    pixels: list[list[list[int]]] = Field(min_length=1, max_length=128)
    clusters: int = Field(ge=2, le=24)


def infer(item):
    from sklearn.cluster import MiniBatchKMeans
    w, h = len(item.pixels[0]), len(item.pixels)
    if not 1 <= w <= 128 or any(len(row) != w for row in item.pixels):
        raise HTTPException(422, "Expected rectangular RGB rows up to 128 wide")
    if any(len(pixel) != 3 or min(pixel)<0 or max(pixel)>255
           for row in item.pixels for pixel in row):
        raise HTTPException(422, "Expected RGB triples in 0 to 255")
    if w*h < item.clusters:
        raise HTTPException(422, "Too many clusters for this image")
    rgb = np.array(item.pixels, dtype=float).reshape(-1,3)
    y, x = np.indices((h,w))
    features = np.column_stack([rgb, 65*x.ravel()/w, 65*y.ravel()/h])
    labels = MiniBatchKMeans(n_clusters=item.clusters, random_state=42,
                             n_init=4).fit_predict(features)
    distinct = np.unique(labels)
    output = np.empty_like(rgb)
    for label in distinct:
        output[labels == label] = rgb[labels == label].mean(0)
    return {"segmented": output.reshape(h,w,3).astype(int).tolist(),
            "rmse": float(np.sqrt(np.mean((output-rgb)**2)))}, len(distinct)<item.clusters


@app.middleware("http")
async def monitor(request, call_next):
    if request.url.path != "/predict":
        return await call_next(request)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        with lock:
            counts[str(status)] += 1
            latencies.append((time.perf_counter()-start)*1000)


@app.get("/health")
def health():
    return {"status": "ready", "project": app.title}


@app.get("/metrics")
def metrics():
    with lock:
        rate = sum(flags)/max(len(flags), 1)
        return {"requests": sum(counts.values()), "status_codes": dict(counts),
                "p95_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else 0,
                "window": len(flags), "warning_rate": rate,
                "alert": len(flags) >= 20 and rate >= .2}


@app.post("/predict")
def predict(item: Input):
    result, flag = infer(item)
    with lock:
        flags.append(bool(flag))
    return {**result, "warning": bool(flag)}
