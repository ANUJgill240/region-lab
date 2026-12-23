# How many colors does a photograph need?

Try switching from three clusters to six and then to 24. Watch where the edges change.

[Compare both photos](https://anujgill240.github.io/region-lab/) · [Training code](train.py) · [API tests](test_api.py)

![Original flower beside the six-cluster version](docs/flower-6.jpg)

On the left is the original photograph. On the right, every pixel takes one of six colors. I grouped pixels using both RGB values and their position, so nearby pixels with similar colors are more likely to end up together.

## Where extra colors help

On the China photograph, going from three clusters to six cut the RGB reconstruction error from **25.7 to 17.9**. Going from 12 to 24 brought it from **13.1 to 10.2**. You can decide whether the extra detail is worth doubling the palette.

I fit mini-batch k-means on 12,000 sampled pixels per photo, assigned every pixel to a cluster and replaced each cluster with its mean color.

This experiment measures how closely the colors match the original. It says nothing about whether the model found the outline of a flower. For that, I’d need a labeled mask.

[![ML checks](https://github.com/ANUJgill240/region-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/ANUJgill240/region-lab/actions/workflows/tests.yml)

## Reproduce the experiment

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python train.py
python check.py
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. The photographs come bundled with scikit-learn.

## Local inference

Send a rectangular array of RGB triples from 0 to 255, up to 128 × 128 pixels. Mini-batch k-means fits the supplied image at request time. The monitor flags fewer active clusters than requested.

Use a trusted checkout. Joblib models can execute Python when loaded. Only use the supplied artifact from a source you trust or regenerate it with train.py. Install requirements as above. Retraining is optional.

```sh
python -m unittest -v test_api
python -m uvicorn api:app --host 127.0.0.1 --port 8106
```

Open [Swagger UI](http://127.0.0.1:8106/docs) and try POST /predict with [sample.json](sample.json). The GitHub Pages site is a separate static explorer.

## Monitoring

GET /health reports readiness. GET /metrics reports status counts, p95 latency over the last 500 requests and a warning rate over the last 100 successful predictions. An alert appears at 20% warnings with at least 20 predictions. These are demonstration thresholds. Counters are per process and reset on restart. No request bodies are stored by the monitor. Input warnings cannot establish accuracy loss without outcome labels.

GitHub Actions validates the saved evaluation results, API responses, rejection handling and alert threshold on pushes and pull requests.

## Data and attribution

[China](https://www.flickr.com/photos/danielbuechele/6061409035/) and [Flower](https://www.flickr.com/photos/vultilion/6056698931/) via scikit-learn. [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The right panel shows the recolored image.

Anuj · Developed with assistance from OpenAI Codex.

Original photos by Daniel Buechele and Vultilion.
