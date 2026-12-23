# Street View geolocalization

Predicting where a Street View photo was taken, from the pixels alone. The study area covers ten US states, about 3 million km².

The map is divided into cells with [S2 geometry](https://s2geometry.io/), so that geolocalization becomes a classification problem. A frozen ResNet-50 feeds three classifiers, one for each cell size, and their outputs are combined to choose the location.

Final project for the *Vision and Cognitive Systems* course, MSc in Data Science, University of Padua, by Arturo Bevilacqua, Matteo Camillo and Daniele Gelmini.

![Partitioning of the study area at three resolutions](docs/images/partitioning_s2_mp16.png)

## Results

Share of test images located within a given distance of the true position:

| Model | 5 km | 25 km | 100 km | Median error |
|---|---:|---:|---:|---:|
| Single head | 1.6% | 12.8% | 28.7% | 390 km |
| Multi-head | 2.7% | 14.8% | 31.2% | 357 km |
| Multi-head + MP-16 images | 3.0% | 16.8% | 34.1% | 304 km |
| Multi-head + MP-16 images + CBAM attention | 3.0% | 16.8% | 34.6% | 295 km |

All rows use the same 6,145 test images. On the full test set of 10,076 images the three multi-head models reach 31.0%, 33.4% and 33.9% within 100 km.

- The multi-head model gains 2.5 points within 100 km over the single head (95% interval 1.8 to 3.3). Part of the gain may come from the inference rule: the single head predicts the center of the cell, the multi-head model the centroid of its training images.
- Adding images from MP-16 brings about 3 more points. CBAM changes little.
- Accuracy within 1 km is below 0.2% for every model.

## Method

1. **Scene filter.** A ResNet-50 trained on Places365 labels each image as indoor, urban or natural. Indoor images are removed.
2. **Partitioning.** An S2 cell is split into four until it holds at most 50, 100 or 200 training images. This gives 4,742, 2,509 and 1,337 classes.
3. **Model.** ImageNet backbone (ResNet-50 or Inception-v4), optional CBAM attention, one linear head per partitioning. The loss gives more weight to the finer levels.
4. **Inference.** Each of the smallest cells is scored by adding the normalised probabilities of the cells that contain it at every level. The prediction is the centroid of the training images in the best cell.

Separate models for urban and natural scenes were also tested. They did not improve on the single model.

## Repository

```
configs/      training configurations, one per experiment
notebooks/    scene filter, partitioning, training, inference (run in this order)
src/          datasets, partitioning, models, training loop, metrics, inference pipeline
scripts/      analyze_results.py recomputes the results above
tests/        unit tests
outputs/      training histories and saved test predictions
```

## Usage

```bash
pip install -r requirements.txt
python -m pytest tests
python scripts/analyze_results.py   # uses the saved predictions, no GPU needed
```

Training needs a GPU and the images:

- [OSV-mini-129k](https://www.kaggle.com/datasets/josht000/osv-mini-129k), a subset of [OpenStreetView-5M](https://osv5m.github.io/), goes in `data/raw/osv5m/`.
- The MP-16 images are downloaded by the first notebook. It reads their list from `data/metadata/original-datasets/metadata_mp16_for_osvmini.csv`.

## References

- Müller-Budack et al., *Geolocation Estimation of Photos using a Hierarchical Model and Scene Classification*, ECCV 2018
- Astruc et al., *OpenStreetView-5M: The Many Roads to Global Visual Geolocation*, CVPR 2024
- Woo et al., *CBAM: Convolutional Block Attention Module*, ECCV 2018
