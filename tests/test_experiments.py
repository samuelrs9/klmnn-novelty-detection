import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.io import loadmat

from scripts.datasets import Datasets
from scripts.main_sim_4 import run as run_scaling
from scripts.manager import ExperimentManager, ExperimentSplit, main as run_experiment
from scripts.metrics_report import MetricsReport
from scripts.predict import main as predict_main
from scripts.simple_split import select_classes, train_test_indices
from scripts.synthetic_datasets import concentric_circles, horizontal_lines, parabolas, uniform_distributions
from models import KLMNNNoveltyDetector, KNNNoveltyDetector


class DataTests(unittest.TestCase):
    def test_real_loaders_preserve_matlab_columns_and_labels(self):
        root = Path(__file__).resolve().parents[1] / "datasets"
        datasets = Datasets(root)
        iris, iris_y = datasets.load_iris()
        self.assertEqual(iris.shape, (150, 4))
        assert_array_equal(np.unique(iris_y, return_counts=True)[1], [50, 50, 50])
        glass, glass_y = datasets.load_glass()
        self.assertEqual(glass.shape, (214, 9))
        assert_array_equal(np.unique(glass_y), np.arange(1, 7))
        libras, libras_y = datasets.load_libras()
        self.assertEqual(libras.shape, (381, 14))
        self.assertEqual(len(libras_y), len(libras))
        body, body_y = datasets.load_body_poses()
        self.assertEqual(body.shape[1], 9)
        assert_allclose(body[0], [13.955463, 17.723555, -76.053688, -73.654007,
                                 21.370531, 69.175179, 27.032269, 65.370598, 13.910857])
        self.assertEqual(body_y[0], 1)

    def test_mnist_reads_local_idx_and_checks_payload_size(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "mnist"
            root.mkdir()
            images = root / "train-images.idx3-ubyte"
            data = pack(">4I", 2051, 2, 2, 2) + bytes(range(8))
            images.write_bytes(data)
            labels = root / "train-labels-idx1-ubyte.gz"
            labels.write_bytes(gzip.compress(pack(">2I", 2049, 2) + bytes([0, 9])))
            datasets = Datasets(directory)
            X, y = datasets.load_mnist()
            assert_array_equal(X, [[0, 1, 2, 3], [4, 5, 6, 7]])
            assert_array_equal(y, [1, 10])
            assert_array_equal(datasets.load_mnist(1)[0], X[:1])
            with self.assertRaisesRegex(ValueError, "num_samples"):
                datasets.load_mnist(3)
            images.write_bytes(data[:-1])
            with self.assertRaisesRegex(ValueError, "payload size"):
                datasets.load_mnist()

    def test_class_holdout_keeps_training_and_evaluation_disjoint(self):
        y = np.repeat([2, 5, 9], 10)
        rng = np.random.default_rng(0)
        known, held = select_classes(y, 1, rng)
        split = ExperimentSplit.from_pool(np.arange(len(y))[:, None], y, 0.8, held, rng)
        assert_array_equal(np.unique(split.y_train), known)
        assert_array_equal(np.unique(split.y_eval, return_counts=True)[1], [2, 2, 2])
        self.assertEqual(len(split.y_train), 16)
        self.assertFalse(np.intersect1d(split.train_indices, split.eval_indices).size)
        assert_array_equal(train_test_indices(y, 0.8, held, np.random.default_rng(0))[0],
                           train_test_indices(y, 0.8, held, np.random.default_rng(0))[0])

    def test_synthetic_test_grids_and_matlab_export(self):
        rng = np.random.default_rng(42)
        for generator, size in ((horizontal_lines, 90_000), (parabolas, 100_000),
                                (concentric_circles, 103_040)):
            data = generator(rng)
            self.assertEqual(data.xtest.shape, (size, 2))
            assert_array_equal(np.unique(data.ytrain, return_counts=True)[1], [25, 50, 25])
            assert_array_equal(np.unique(data.ytest), [-1, 1, 2, 3])
        uniform = uniform_distributions(rng, num_points=22, num_test=3, num_dim=4)
        self.assertEqual(uniform.xtrain.shape, (20, 4))
        self.assertEqual(uniform.xtest.shape, (15, 4, 5))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.mat"
            uniform.save_mat(path)
            stored = loadmat(path)
            assert_allclose(stored["X"], uniform.X)
            assert_array_equal(stored["ytest"].ravel(), uniform.ytest)


class ReportingTests(unittest.TestCase):
    def test_manager_paper_iris_writes_validation_and_multiclass_reports(self):
        datasets = Path(__file__).resolve().parents[1] / "datasets"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("scripts.manager.create_run_directory", return_value=root) as create_run:
                run_experiment(argv=["paper", "iris", "--repetitions", "1", "--grid-points", "1",
                                     "--datasets-dir", str(datasets)])
            create_run.assert_called_once_with("iris")
            with (root / "validation_summary.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 7)
            with (root / "prediction/class_scores.csv").open() as handle:
                methods = {row["method"] for row in csv.DictReader(handle) if row["class"] == "macro avg"}
            self.assertEqual(methods, {"knn", "lmnn", "klmnn", "knfst", "mcsvm"})

    def test_ordered_confusion_matrices_and_undefined_mcc(self):
        report = MetricsReport.from_labels([2, 2, 9, -1], [9, 2, 9, -1], labels=[2, 9, -1])
        assert_array_equal(report.confusion_matrix, [[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        assert_allclose(report.f1, [2 / 3, 2 / 3, 1])
        novelty = MetricsReport.for_novelty([2, 2, 9, -1], [False, True, False, True])
        assert_array_equal(novelty.confusion_matrix, [[2, 1], [0, 1]])
        assert_allclose(novelty.mcc, [1 / np.sqrt(3)] * 2)
        constant = MetricsReport.for_novelty([2, -1], [False, False])
        self.assertTrue(np.isnan(constant.mcc).all())

    def test_class_radius_diagnostics_are_unscaled(self):
        model = KNNNoveltyDetector(n_neighbors=1, min_neighbors=1, threshold=2).fit(
            [[0], [1], [3]], [2, 2, 2]
        )
        stats = model.class_radius_statistics_
        assert_allclose(stats["mean"], [4 / 3])
        assert_allclose(stats["median"], [1])
        assert_allclose(stats["std"], [np.sqrt(1 / 3)])
        assert_allclose(stats["max"], [2])
        assert_allclose(model.class_radii_, 2 * stats["unscaled_radius"])

    def test_changing_rejection_settings_matches_refitting(self):
        X = [[0], [1], [3], [10], [11], [13]]
        y = [2, 2, 2, 5, 5, 5]
        queries = [[0.5], [2], [8], [12], [20]]
        fitted = KNNNoveltyDetector(n_neighbors=2, min_neighbors=1).fit(X, y)
        for min_neighbors in (1, 2):
            for threshold in (0.0, 0.8, 1.3):
                reference = KNNNoveltyDetector(n_neighbors=2, min_neighbors=min_neighbors,
                                               threshold=threshold).fit(X, y)
                assert_array_equal(fitted.predict_novelty(queries, threshold=threshold,
                                                          min_neighbors=min_neighbors),
                                   reference.predict_novelty(queries))

    def test_manager_selects_on_calibration_and_saves_test_predictions(self):
        X_train = np.array([[0.0], [1.0], [10.0], [11.0]])
        y_train = np.array([2, 2, 5, 5])
        calibration = ExperimentSplit(X_train, y_train, np.array([[0.5], [10.5], [5.0]]),
                                      np.array([2, 5, -1]), np.arange(4), np.arange(3))
        test = ExperimentSplit(X_train, y_train, np.array([[0.75], [20.0]]),
                               np.array([2, -1]), np.arange(4), np.arange(2),
                               feature_mean=np.array([100.0]), feature_scale=2.0)
        grids = {"knn": {"n_neighbors": [1], "min_neighbors": [1], "threshold": [0.1, 1.0]}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = ExperimentManager(directory)
            selected = manager.run_experiments(grids, [calibration, calibration])
            self.assertEqual(selected["knn"]["parameters"]["threshold"], 1)
            self.assertEqual(selected["knn"]["validation_mcc"], 1)
            with (root / "calibration.csv").open() as handle:
                trials = list(csv.DictReader(handle))
            self.assertEqual(len(trials), 4)
            self.assertEqual(len({(row["split"], row["fit_group"]) for row in trials}), 2)
            with (root / "knn_grid_summary.csv").open() as handle:
                best, = csv.DictReader(handle)
            self.assertEqual((best["n_neighbors"], best["min_neighbors"]), ("1", "1"))
            self.assertEqual(json.loads(best["parameters"]), selected["knn"]["parameters"])
            self.assertEqual(json.loads((root / "knn_best.json").read_text())["knn"]["validation_mcc"], 1)
            rows = manager.run_evaluation_tests(selected, [test])
            self.assertEqual(rows[0]["mcc"], 1)
            with np.load(root / "predictions.npz") as predictions:
                assert_array_equal(predictions["knn_0"], [2, -1])
            with np.load(root / "evaluation_splits.npz") as splits:
                assert_array_equal(splits["X_eval_0"], test.X_eval)

            (root / "calibration.csv").unlink()
            with patch("sys.argv", ["novelty-predict", directory]):
                predict_main()
            with np.load(root / "prediction/predictions.npz") as predictions:
                assert_array_equal(predictions["knn_0"], [2, -1])

            queries = root / "queries.npy"
            np.save(queries, [[121.0], [160.0]])
            output = root / "new"
            with patch("sys.argv", ["novelty-predict", directory, "--queries", str(queries),
                                    "--output-dir", str(output)]):
                predict_main()
            with np.load(output / "predictions.npz") as predictions:
                assert_array_equal(predictions["knn_0"], [5, -1])
            self.assertTrue((output / "prediction_timing.csv").is_file())

    def test_saved_klmnn_diagnostics_reconstruct_the_learned_coordinates(self):
        X = np.array([[0, 0], [0, 0.1], [0.1, 0], [0.1, 0.1],
                      [5, 5], [5, 5.1], [5.1, 5], [5.1, 5.1]])
        y = np.repeat([1, 4], 4)
        queries = np.array([[0.05, 0.05], [2.5, 2.5], [5.05, 5.05]])
        options = {"n_neighbors": 2, "kernel": "poly"}
        split = ExperimentSplit(X, y, queries, np.array([1, -1, 4]), np.arange(8), np.arange(3))
        reference = KLMNNNoveltyDetector(**options).fit(X, y).transform(queries)
        with tempfile.TemporaryDirectory() as directory:
            ExperimentManager(directory).run_evaluation_tests({"klmnn": {"parameters": options}}, [split])
            with np.load(Path(directory) / "klmnn_diagnostics_0.npz") as saved:
                scaled = (queries - saved["input_mean"]) / saved["input_scale"]
                gram = (scaled @ saved["kernel_training_features"].T + 0.5) ** saved["degree"]
                gram = gram - gram.mean(axis=1, keepdims=True) - saved["kernel_column_mean"] + saved["kernel_grand_mean"]
                projected = gram @ saved["kernel_dual"]
                coordinates = (projected - saved["projected_mean"]) / saved["projected_scale"]
                assert_allclose(coordinates @ saved["lmnn_transform"].T, reference, atol=1e-12)
                assert_array_equal(saved["classes"], [1, 4])
                self.assertEqual(len(saved["kernel_eigenvalues"]), projected.shape[1])

    def test_scaling_writes_both_sweeps_and_reuses_shared_condition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(output_dir=root, seed=0, method=["knn"], grid_points=2,
                                   max_neighbors=1, repetitions=1, test_points=2, test_repetitions=2,
                                   sweep="both", sample_counts=[16, 20], dimensions=[2, 3],
                                   fixed_sample_count=16, fixed_dimension=2, plots=False)
            run_scaling(args)
            with (root / "sample_count.csv").open() as handle:
                sizes = list(csv.DictReader(handle))
            with (root / "dimension.csv").open() as handle:
                dimensions = list(csv.DictReader(handle))
            self.assertEqual({row["sample_count"] for row in sizes}, {"16", "20"})
            self.assertEqual({row["dimension"] for row in dimensions}, {"2", "3"})
            self.assertEqual(sizes[0], dimensions[0])
            self.assertEqual(sizes[0]["splits"], "2")
            self.assertEqual(len(list(root.glob("N=*-DIM=*/predictions.npz"))), 3)
