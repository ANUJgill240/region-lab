from pathlib import Path
import csv
import hashlib
import json
import urllib.request
import zipfile

import numpy as np

out = Path('docs')
out.mkdir(exist_ok=True)
rng = np.random.default_rng(42)


def download(name, url, digest):
    path = Path(name)
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected version of {name}')
    return path



from sklearn.datasets import load_sample_image
from sklearn.cluster import MiniBatchKMeans
from PIL import Image

options = []
errors = []
for scene in ["china", "flower"]:
    image = load_sample_image(scene+".jpg")
    h,w,_ = image.shape
    yy,xx = np.indices((h,w))
    rgb = image.reshape(-1,3).astype(float)
    features = np.column_stack([rgb, 65*xx.ravel()/w, 65*yy.ravel()/h])
    sample = rng.choice(len(rgb), 12000, replace=False)
    for k in [3,6,12,24]:
        model = MiniBatchKMeans(n_clusters=k, n_init=4, random_state=42).fit(features[sample])
        labels = model.predict(features)
        colors = np.array([rgb[labels == j].mean(0) for j in range(k)])
        output = colors[labels]
        rmse = np.sqrt(np.mean((output-rgb)**2))
        errors.append(rmse)
        pair = np.hstack([image, output.reshape(image.shape).astype("uint8")])
        filename = f"{scene}-{k}.jpg"
        Image.fromarray(pair).save(out/filename, quality=90)
        options.append([f"{scene.title()} / {k} clusters", f"RGB error {rmse:.1f}", filename])
metrics = {"Photos": 2, "Variants": len(options), "Lowest RMSE": round(min(errors), 2)}

assert len(options) >= 2 and all(len(row) == 3 for row in options)
assert all(np.isfinite(float(v)) for v in metrics.values())
payload = dict(metrics=metrics, options=options)
(out / 'results.js').write_text('const results = ' + json.dumps(payload, allow_nan=False, default=float) + ';', encoding='utf8')
print(metrics)

# Serving artifact
import joblib
bundle = None
example = dict(pixels=[[[210,45,20],[215,50,25]],[[20,50,210],[25,45,210]]], clusters=2)
joblib.dump(bundle, "model.joblib", compress=3)
Path("sample.json").write_text(json.dumps(example, indent=2), encoding="utf8")
