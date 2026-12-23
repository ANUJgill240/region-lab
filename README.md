# Region lab

**How does the number of clusters change image segmentation?**

[Explore results](https://anujgill240.github.io/region-lab/) · [Training code](train.py) · [Validation checks](check.py)

Group pixels by RGB color and spatial position with mini-batch k-means. Fit on 12,000 sampled pixels per photograph and render all pixels using cluster mean colors. Compare reconstruction error across cluster counts.

## Results

| Measure | Result |
| --- | ---: |
| Photos | 2 |
| Variants | 8 |
| Lowest RMSE | 9.32 |

![Original and six-cluster image](docs/flower-6.jpg)

## Limits

Color RMSE measures fidelity, not semantic accuracy. Two photographs are a visual experiment. Images from scikit-learn by Daniel Buechele and Vultilion, CC BY 2.0. The segmented versions are adaptations.

## Reproduce the experiment

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python train.py
python check.py
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. The training script checks downloaded data against recorded SHA-256 hashes. If a source changes or the download fails, place the matching file in the repository root using the filename in train.py. The browser explores precomputed results locally. No inference service is required.

## Data and attribution

[China](https://www.flickr.com/photos/danielbuechele/6061409035/) and [Flower](https://www.flickr.com/photos/vultilion/6056698931/) via scikit-learn. [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Cropped in neither view. The right panel shows a color transformation.

Anuj · Developed with assistance from OpenAI Codex.
