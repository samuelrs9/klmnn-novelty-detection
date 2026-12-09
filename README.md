# klmnn-novelty-detection

Python implementations of multiclass novelty detection using Euclidean KNN, linear LMNN, and kernel LMNN. The package also includes KNFST, kernel PCA novelty detection, one-class SVM, and multiclass SVM for comparison. [Research paper](https://doi.org/10.1016/j.eswa.2020.114193)

## Installation

Use Python 3.11 or newer. To create and activate a Conda environment with Python 3.11, run these commands.

```bash
conda create --name klmnn python=3.11 pip
conda activate klmnn
```

From the repository root, install the package with plotting support.

```bash
python -m pip install -e '.[plots]'
```

## Interactive browser demo

From the repository root, start the local explorer. It opens in your browser and runs the Python detectors on your machine.

```bash
novelty-browser
```

Choose a simulated dataset or **Custom points**. Set the number of classes, select a drawing class, then click anywhere in the feature-space frame to add points. Use **Remove** to delete a nearby point. Choose a detector, adjust its training parameters, and click **Fit model**. The training log shows fit progress and elapsed time. Accepted regions use muted class colors, and novel regions appear light gray. Kernel PCA shows a single accepted region because it detects novelty without assigning known classes. Change the threshold and click **Apply** to update the region using the fitted model. Editing points or training parameters requires training again.

Use the **+** and **−** buttons or scroll over the plot to zoom. Hold the middle mouse button and drag to pan. Click the zoom percentage to return to the full view. The **Testing grid** menu offers scales from 1× to 5×, with grid heights of 240, 480, 720, 960, and 1280 samples. The width follows the drawing frame. Changing the scale or resizing the plot redraws the decision regions using the fitted model. The canvas also samples the simulated curves to show narrow accepted regions. Edits stay in the current browser tab. Use `novelty-browser --no-open --port 8765` to open the printed URL yourself. Press Ctrl+C in the terminal to stop the server.

## Simulated demo

Generate a decision-region plot in the style of Figure 5. The demo uses fixed hyperparameters for each dataset and method. It runs without a grid search.

```bash
novelty-demo --seed 0
```

Each run writes one row per dataset and method to `scripts/runs-demo-<timestamp>/results.csv`, including the seed, train and test counts, positive class, precision, recall, F1, MCC, AFR, and the four confusion counts. The demo counts inliers as positive by default. Pass `--positive-class novelty` to reproduce the earlier scoring convention. The figure opens in a window by default. Add `--pdf` to save it to `scripts/runs-demo-<timestamp>/figure5.pdf`, or use `--output-dir DIR` to export it to a chosen directory. Each row shows one dataset (horizontal lines, parabolas, or concentric circles). The first column shows the labeled training samples. The next seven show where each detector accepts points as known (gray) or rejects them as novel (white). To generate a single row, pass `lines`, `parabolas`, or `circles` after `novelty-demo`.

The presets use the original figure's neighbor counts. The remaining settings were selected by mean validation MCC on ten seeded splits in Python. [Demo presets](scripts/cli.py)

## Python API

Train on samples from known classes. `predict` returns a known class label or `-1` for novelty by default. `predict_novelty` returns a Boolean mask, and `transform` returns the coordinates used for neighbor search.

```python
import numpy as np

from scripts.main_iris import iris_split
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

| Comparison method | `--method` | Class in `models.others` | Prediction |
| --- | --- | --- | --- |
| KNFST | `knfst` | `KNFSTNoveltyDetector` | Nearest projected class or the novelty label |
| KPCA novelty detection (KPCANOV in the paper) | `kpca` | `KPCANoveltyDetector` | `+1` for known samples and `-1` for novel samples |
| One-class SVM | `osvm` | `OneClassSVMNoveltyDetector` | Class with the highest one-class score or the novelty label |
| Multiclass SVM | `mcsvm` | `MultiClassSVMNoveltyDetector` | Class with the highest calibrated probability or the novelty label |

The comparison detectors support `fit(X_train, y_train)`, `predict(X_test)`, and `predict_novelty(X_test)`. KPCA also accepts `fit(X_train)`. [Comparison models](models/others)

## Experiments

### Custom runs

`python -m scripts.manager` selects settings by mean validation Matthews correlation coefficient (MCC). Use `--repetitions`, `--grid-points`, and `--max-neighbors` to control the search. Repeat `--method` to run a subset of detectors. Use `--datasets-dir` if the real datasets are stored outside the repository's `datasets/` directory.

Run the commands from the repository root. Each experiment creates a new directory at `scripts/runs-<experiment-name>-<timestamp>/` and prints its path when it finishes. The directory name uses a UTC timestamp with microsecond precision. Pass `--output-dir` to choose a different location.

| Study | Command name |
| --- | --- |
| Class holdout on real datasets | `iris`, `glass`, `libras`, `body` |
| Synthetic decision regions | `lines`, `parabolas`, `circles` |
| Training sample count and feature dimension sweeps | `scaling` |

```bash
# Run just the four comparison methods on Iris. Omit the method flags to run all seven detectors.
python -m scripts.manager iris --method knfst --method kpca --method osvm --method mcsvm
python -m scripts.manager circles --repetitions 2 --grid-points 2
python -m scripts.manager scaling \
  --sample-counts 100 200 --fixed-sample-count 100 --fixed-dimension 2 \
  --dimensions 2 3 --test-points 100 --test-repetitions 2 --repetitions 2 --grid-points 2
```

Every study saves per-split calibration scores in `calibration.csv`, a per-method summary in `validation_summary.csv`, the split arrays in `calibration_splits.npz`, and the selected settings in `selected.json`. The synthetic studies evaluate the selected models on separate test data and save `evaluation.csv`, `test_summary.csv`, `evaluation_splits.npz`, and `predictions.npz`. Scaling saves these files for each sweep condition and writes aggregate `sample_count.csv` and `dimension.csv` reports. Use `--sweep samples` or `--sweep dimensions` to run one scaling sweep.

### Run the paper's experiments

From the repository root, run all six tables with the paper's class holdouts, ten validation splits, and 50 grid points for each continuous parameter. Each study prints its output directory under `scripts/runs-<study>-<timestamp>/`. [Paper, Sections 4.1–4.4](https://doi.org/10.1016/j.eswa.2020.114193)

```bash
python -m scripts.manager paper
```

The manager selects the methods for each table automatically. Tables **1 and 3** include KNN, LMNN, KLMNN, and all four comparison methods. Tables **2 and 4** report KNN, LMNN, and KLMNN across neighbor settings. Tables **5 and 6** compare those three with KNFST and multiclass SVM on class prediction.

To run a single study, pass its name. For example, this runs Iris for Tables 3 and 6.

```bash
python -m scripts.manager paper iris
```

| Table | Study and experiment code | Results in the study directory |
| --- | --- | --- |
| 1 · Synthetic novelty detection | `lines` ([main_sim_1.py](scripts/main_sim_1.py)), `parabolas` ([main_sim_2.py](scripts/main_sim_2.py)), `circles` ([manager.py](scripts/manager.py)) | Test F1 and MCC in `test_summary.csv` |
| 2 · Parabolas by K and κ | `parabolas`, evaluated at each calibrated pair | Test MCC in `prediction/K=*-kappa=*/test_summary.csv` |
| 3 · Real-data novelty detection | `iris` ([manager.py](scripts/manager.py)), `glass` ([main_glass.py](scripts/main_glass.py)), `body` (KGD, [main_body.py](scripts/main_body.py)), `libras` ([main_libras.py](scripts/main_libras.py)) | Mean validation F1 and MCC in `validation_summary.csv` |
| 4 · KGD by K and κ | `body`, with nine classes held out | Mean validation MCC in `knn_grid_summary.csv` |
| 5 · Uniform distributions | `uniform`, using the [main_sim_4.py](scripts/main_sim_4.py) settings with 1,000 training samples, 10 dimensions, K = 3 and κ = 1 | Per-class, macro and weighted scores in `class_scores.csv` |
| 6 · Iris classification | `iris`, pooling predictions across the ten splits | Per-class, macro and weighted scores in `prediction/class_scores.csv` |

Exact numerical agreement with the paper is unverified. For Table 1, the circles generator uses 103,040 test points versus the published 201,270. For Table 4, the smallest training class limits the default run to K ≤ 3.

### Prediction and reporting

Set `circles_run` to the path printed by the circles experiment.

```bash
circles_run='scripts/runs-circles-<timestamp>'
python -m scripts.predict "$circles_run"
python -m scripts.predict "$circles_run" --method klmnn --queries queries.npy --output-dir "$circles_run/new-prediction"
python -m scripts.predict "$circles_run" --knn-grid
python -m scripts.reporting "$circles_run"
```

`python -m scripts.predict` refits the saved settings without repeating the search. It uses the saved evaluation splits when available and falls back to the calibration splits. Replayed calibration scores are summarized in `validation_replay_summary.csv`. Use `--splits` to choose a split archive and `--split` to select one zero-based split. The default output is the run's `prediction/` directory. Prediction keys follow the format `klmnn_0`, with the output split numbering starting at zero.

Pass `--queries` with a two-dimensional NumPy feature array to use the training rows from one saved split, defaulting to split zero. This writes `predictions.npz` and `prediction_timing.csv`. For runs that saved training-only feature scaling, the command applies that scaling to the query rows. Older archives without scaling parameters require queries in the same feature space as their saved training rows.

Calibration writes `knn_grid_summary.csv` with the best mean validation MCC and associated scores for each method and `K`/`kappa` pair. It also writes `knn_best.json` with each neighbor method's overall best configuration. Use `python -m scripts.reporting` to generate those reports from an existing calibration CSV and `python -m scripts.predict --knn-grid` to predict using the best configuration for every pair.

KLMNN evaluation and standalone prediction save `klmnn_diagnostics_<split>.npz` with the training kernel basis, retained eigenvalues, centering and scaling parameters, LMNN transform, and class radii. A fitted KLMNN detector exposes the same arrays through `projection_diagnostics()`.

### Plots

Install the plotting extra for PDF output. Pass `--plots` to `lines`, `parabolas`, or `circles` for decision regions, or to `scaling` for sweep figures.

```bash
python -m pip install -e '.[plots]'
python -m scripts.manager circles --plots --repetitions 2 --grid-points 2
```

Use `circles_run` from the prediction examples or set it to the new run path printed by the command above.

```bash
python -m scripts.plots classes "$circles_run" --partition eval
python -m scripts.plots calibration "$circles_run" --method klmnn
python -m scripts.plots calibration "$circles_run" --method klmnn --parameter threshold degree
python -m scripts.plots boxplot "$circles_run"
```

The standalone command saves PDFs in the run's `plots/` directory. Class plots support two or three zero-based feature indices via `--features`. Calibration curves show mean validation scores with the other settings fixed to the selected configuration. Passing two parameter names draws a heatmap. Box plots compare per-split MCC and average false rate (AFR) by default. They use separate evaluation scores when available, otherwise they use validation scores for the selected settings. Use `--source calibration` to explicitly plot from calibration.

### Local MNIST data

Place the MNIST training IDX files under `datasets/mnist/`. The loader accepts `train-images.idx3-ubyte` and `train-labels.idx1-ubyte`, their hyphenated equivalents, and gzip-compressed copies.

```python
from scripts.datasets import Datasets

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
