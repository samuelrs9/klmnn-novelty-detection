# klmnn-novelty-detection

Python implementations of multiclass novelty detection using Euclidean KNN, linear LMNN, and kernel LMNN. The package also includes KNFST, kernel PCA novelty detection, one-class SVM, and multiclass SVM for comparison. [Research paper](https://doi.org/10.1016/j.eswa.2020.114193)

## Installation

Use Python 3.11 or newer. From the repository root, run the following commands to install the package and try the two fixed-configuration demos.

```bash
python -m pip install -e .
klmnn-demo iris --held-out-class 3 --seed 0
klmnn-demo circles --seed 0
```

## Python API

Train on samples from known classes. `predict` returns a known class label or `-1` for novelty by default. `predict_novelty` returns a Boolean mask, and `transform` returns the coordinates used for neighbor search.

```python
import numpy as np

from experiments.main_iris import iris_split
from models import KLMNNNoveltyDetector

X_train, y_train, X_test, _ = iris_split(
    "datasets/iris/iris.mat", np.random.default_rng(0), held_out_class=3
)
detector = KLMNNNoveltyDetector(n_neighbors=5, min_neighbors=2, threshold=1.2)
detector.fit(X_train, y_train)
predictions = detector.predict(X_test)
is_novel = detector.predict_novelty(X_test)
```

Import `KNNNoveltyDetector` and `LMNNNoveltyDetector` from `models` for the Euclidean and linear variants. Each class needs at least `n_neighbors + 1` training samples. LMNN and KLMNN require at least two known classes. For KLMNN, use `kernel_width` and `reduction_ratio` with the default Gaussian kernel, or set `kernel="poly"` and specify `degree`. [Core models](models)

| Comparison method | Class in `models.others` | Prediction |
| --- | --- | --- |
| KNFST | `KNFSTNoveltyDetector` | Nearest projected class or the novelty label |
| KPCA novelty detection | `KPCANoveltyDetector` | `+1` for known samples and `-1` for novel samples |
| One-class SVM | `OneClassSVMNoveltyDetector` | Class with the highest one-class score or the novelty label |
| Multiclass SVM | `MultiClassSVMNoveltyDetector` | Class with the highest calibrated probability or the novelty label |

The comparison detectors support `fit(X_train, y_train)`, `predict(X_test)`, and `predict_novelty(X_test)`. KPCA also accepts `fit(X_train)`. [Comparison models](models/others)

## Experiments

`klmnn-experiment` selects settings by mean validation Matthews correlation coefficient (MCC). Use `--repetitions`, `--grid-points`, and `--max-neighbors` to control the search. Repeat `--method` to run a subset of detectors. Use `--datasets-dir` if the real datasets are stored outside the repository's `datasets/` directory.

| Study | Command name |
| --- | --- |
| Class holdout on real datasets | `iris`, `glass`, `libras`, `body` |
| Synthetic decision regions | `lines`, `parabolas`, `circles` |
| Training sample count and feature dimension sweeps | `scaling` |

```bash
klmnn-experiment iris --output-dir /tmp/klmnn-iris --repetitions 2 --grid-points 2
klmnn-experiment circles --output-dir /tmp/klmnn-circles --repetitions 2 --grid-points 2
klmnn-experiment scaling --output-dir /tmp/klmnn-scaling \
  --sample-counts 100 200 --fixed-sample-count 100 --fixed-dimension 2 \
  --dimensions 2 3 --test-points 100 --test-repetitions 2 --repetitions 2 --grid-points 2
```

Every study saves per-split calibration scores in `calibration.csv`, a per-method summary in `validation_summary.csv`, the split arrays in `calibration_splits.npz`, and the selected settings in `selected.json`. The synthetic studies evaluate the selected models on separate test data and save `evaluation.csv`, `test_summary.csv`, `evaluation_splits.npz`, and `predictions.npz`. Scaling saves these files for each sweep condition and writes aggregate `sample_count.csv` and `dimension.csv` reports. Use `--sweep samples` or `--sweep dimensions` to run one scaling sweep.

### Prediction and reporting

```bash
klmnn-predict /tmp/klmnn-circles
klmnn-predict /tmp/klmnn-circles --method klmnn --queries queries.npy --output-dir /tmp/klmnn-new
klmnn-predict /tmp/klmnn-circles --knn-grid
klmnn-report /tmp/klmnn-circles
```

`klmnn-predict` refits the saved settings without repeating the search. It uses the saved evaluation splits when available and falls back to the calibration splits. Replayed calibration scores are summarized in `validation_replay_summary.csv`. Use `--splits` to choose a split archive and `--split` to select one zero-based split. The default output is the run's `prediction/` directory. Prediction keys follow the format `klmnn_0`, with the output split numbering starting at zero.

Pass `--queries` with a two-dimensional NumPy feature array to use the training rows from one saved split, defaulting to split zero. This writes `predictions.npz` and `prediction_timing.csv`. For runs that saved training-only feature scaling, the command applies that scaling to the query rows. Older archives without scaling parameters require queries in the same feature space as their saved training rows.

Calibration writes `knn_grid_summary.csv` with the best mean validation MCC and associated scores for each method and `K`/`kappa` pair. It also writes `knn_best.json` with each neighbor method's overall best configuration. Use `klmnn-report` to generate those reports from an existing calibration CSV and `klmnn-predict --knn-grid` to predict using the best configuration for every pair.

KLMNN evaluation and standalone prediction save `klmnn_diagnostics_<split>.npz` with the training kernel basis, retained eigenvalues, centering and scaling parameters, LMNN transform, and class radii. A fitted KLMNN detector exposes the same arrays through `projection_diagnostics()`.

### Plots

Install the plotting extra for PDF output. Pass `--plots` to `lines`, `parabolas`, or `circles` for decision regions, or to `scaling` for sweep figures.

```bash
python -m pip install -e '.[plots]'
klmnn-experiment circles --output-dir /tmp/klmnn-circles --plots --repetitions 2 --grid-points 2
klmnn-plot classes /tmp/klmnn-circles --partition eval
klmnn-plot calibration /tmp/klmnn-circles --method klmnn
klmnn-plot calibration /tmp/klmnn-circles --method klmnn --parameter threshold degree
klmnn-plot boxplot /tmp/klmnn-circles
```

The standalone command saves PDFs in the run's `plots/` directory. Class plots support two or three zero-based feature indices via `--features`. Calibration curves show mean validation scores with the other settings fixed to the selected configuration. Passing two parameter names draws a heatmap. Box plots compare per-split MCC and average false rate (AFR) by default. They use separate evaluation scores when available, otherwise they use validation scores for the selected settings. Use `--source calibration` to explicitly plot from calibration.

### Local MNIST data

Place the MNIST training IDX files under `datasets/mnist/`. The loader accepts `train-images.idx3-ubyte` and `train-labels.idx1-ubyte`, their hyphenated equivalents, and gzip-compressed copies.

```python
from experiments.datasets import Datasets

X, y = Datasets("datasets").load_mnist(num_samples=1000)
```

Each image is a row of unscaled pixels in IDX order. Labels are shifted to 1–10. Omit `num_samples` to load all training rows.

## Tests

```bash
python -m unittest discover -s tests
```

## Citation

```bibtex
@article{silva2021novelty,
  title={On novelty detection for multi-class classification using non-linear metric learning},
  author={Silva, Samuel Rocha and Vieira, Thales and Mart{\'\i}nez, Dimas and Paiva, Afonso},
  journal={Expert Systems with Applications},
  volume={167},
  pages={114193},
  year={2021},
  publisher={Elsevier}
}
```
