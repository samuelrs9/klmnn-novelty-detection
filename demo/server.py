"""Serve the interactive 2D novelty detection demo on localhost."""

import argparse
import base64
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import perf_counter
import json
import secrets
import webbrowser

import numpy as np

from scripts.cli import DATASETS, DEMO_PARAMETERS
from scripts.manager import DETECTORS

GRID_HEIGHTS = (240, 480, 720, 960, 1280)
MAX_GRID_WIDTH = 7680
MAX_COORDINATE = 32
X_LIMIT, Y_LIMIT = 1.95, 1.3
NEIGHBORS = {"knn", "lmnn", "klmnn"}
UNASSIGNED = 65535
REQUEST_ERRORS = (KeyError, TypeError, ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class Grid:
    width: int = 360
    height: int = GRID_HEIGHTS[0]
    x_limit: float = X_LIMIT
    y_limit: float = Y_LIMIT

    @classmethod
    def from_request(cls, body):
        settings = body.get("grid", {})
        if not isinstance(settings, dict):
            raise ValueError("Expected testing grid settings.")
        height = settings.get("height", body.get("gridHeight", GRID_HEIGHTS[0]))
        if type(height) is not int or height not in GRID_HEIGHTS:
            raise ValueError("Choose a supported testing grid scale.")
        width = settings.get("width", height * 3 // 2)
        if type(width) is not int or not 1 <= width <= MAX_GRID_WIDTH:
            raise ValueError("The testing grid is too wide.")
        x_limit = float(settings.get("xLimit", X_LIMIT))
        y_limit = float(settings.get("yLimit", Y_LIMIT))
        if not (0 < x_limit <= MAX_COORDINATE and 0 < y_limit <= MAX_COORDINATE):
            raise ValueError("The testing grid bounds are out of range.")
        return cls(width, height, x_limit, y_limit)


def fit_model(body, *, progress=None):
    method = body["method"]
    points = np.asarray(body["points"], dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not 1 <= len(points) <= 500
            or not np.isfinite(points).all() or np.any(abs(points[:, :2]) > MAX_COORDINATE)):
        raise ValueError("Provide between 1 and 500 labeled points inside the plot.")
    labels = points[:, 2]
    count = body["classes"]
    if (type(count) is not int or not 1 <= count <= 500 or
            not np.array_equal(np.unique(labels), np.arange(1, count + 1))):
        raise ValueError("Add at least one point to every class before training.")
    parameters = dict(body["parameters"])
    model = DETECTORS[method](**parameters)
    options = {"progress": progress} if method in NEIGHBORS | {"osvm", "mcsvm"} else {}
    if progress is not None:
        progress(f"Fitting {method.upper()} on {len(points)} points across {count} classes")
    model.fit(points[:, :2], labels.astype(int), **options)
    # Probe the analytic curves too: a zero-width accepted ring can fall
    # entirely between the Cartesian grid centers.
    curve = np.empty((0, 2))
    if body.get("dataset") in DATASETS:
        data = DATASETS[body["dataset"]](np.random.default_rng(0))
        curve = data.xtest[data.ytest != -1]
    return method, model, curve


def region_labels(method, model, X, threshold):
    if method in NEIGHBORS:
        return model.predict(X, threshold=threshold)
    if method == "kpca":
        return np.where(model.predict_novelty(X, threshold=threshold), -1, UNASSIGNED)
    if method == "knfst":
        distances = model.class_distances(X)
        winners = distances.argmin(axis=1)
        accepted = distances.min(axis=1) < threshold * model.centroid_separation_
    else:
        scores = model.class_scores(X)
        winners = scores.argmax(axis=1)
        accepted = scores.max(axis=1) >= threshold
    return np.where(accepted, model.classes_[winners], -1)


def region(fitted, threshold, *, grid=Grid(), progress=None):
    method, model, curve = fitted
    if not np.isfinite(threshold) or (method != "osvm" and threshold < 0):
        raise ValueError("Enter a valid decision threshold.")
    if method in NEIGHBORS and threshold < 0.01:
        raise ValueError("The class radius multiplier must be at least 0.01.")
    if method == "mcsvm" and threshold > 1:
        raise ValueError("Use a probability between 0 and 1.")
    width, height = grid.width, grid.height
    x_limit, y_limit = grid.x_limit, grid.y_limit
    curve = curve[np.all(np.abs(curve) < (x_limit, y_limit), axis=1)]
    grid_count = width * height
    probe_count = grid_count + len(curve)
    labels = np.empty(probe_count, dtype="<u2")
    milestone = 25
    for start in range(0, probe_count, 2048):
        stop = min(start + 2048, probe_count)
        row, column = np.divmod(np.arange(start, min(stop, grid_count)), width)
        probes = np.column_stack((((column + 0.5) / width * 2 - 1) * x_limit,
                                  (1 - (row + 0.5) / height * 2) * y_limit))
        if stop > grid_count:
            probes = np.vstack((probes, curve[max(0, start - grid_count):stop - grid_count]))
        predicted = region_labels(method, model, probes, threshold)
        labels[start:stop] = np.maximum(predicted, 0)
        if progress is not None and stop * 100 >= milestone * probe_count:
            progress(f"Decision regions · {milestone}%")
            milestone += 25
    pixels = labels[:grid_count].reshape(height, width)
    curve_labels = labels[grid_count:]
    accepted = curve_labels != 0
    x, y = curve[accepted].T
    columns = np.floor((x + x_limit) * width / (2 * x_limit)).astype(int).clip(0, width - 1)
    rows = np.floor((y_limit - y) * height / (2 * y_limit)).astype(int).clip(0, height - 1)
    # Fill missed narrow regions while preserving the class of accepted grid centers.
    empty = pixels[rows, columns] == 0
    pixels[rows[empty], columns[empty]] = curve_labels[accepted][empty]
    return {"labels": base64.b64encode(pixels).decode(), "width": width, "height": height,
            "xLimit": x_limit, "yLimit": y_limit}


def config():
    datasets = {}
    for name, generate in DATASETS.items():
        data = generate(np.random.default_rng(0))
        datasets[name] = np.column_stack((data.xtrain, data.ytrain)).tolist()
    return {"datasets": datasets, "presets": DEMO_PARAMETERS, "xLimit": X_LIMIT, "yLimit": Y_LIMIT,
            "unassigned": UNASSIGNED, "gridHeights": GRID_HEIGHTS,
            "defaultGridHeight": GRID_HEIGHTS[0], "maxGridWidth": MAX_GRID_WIDTH,
            "maxCoordinate": MAX_COORDINATE, "adaptiveGrid": True}


class Handler(BaseHTTPRequestHandler):
    def reply(self, content, mime="application/json", status=200):
        payload = json.dumps(content).encode() if mime == "application/json" else content
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/config":
            self.reply(config())
            return
        assets = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
        if self.path not in assets:
            self.send_error(404)
            return
        name, mime = assets[self.path]
        self.reply(Path(__file__).with_name(name).read_bytes(), mime)

    def do_POST(self):
        if self.path not in ("/train", "/region"):
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 100000 or self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a JSON dataset.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object.")
            grid = Grid.from_request(body)
        except REQUEST_ERRORS as error:
            self.reply({"error": str(error)}, status=400)
            return
        if self.path == "/train":
            self.train(body, grid)
            return
        try:
            with self.server.models_lock:
                fitted = self.server.models.get(body["token"])
            if fitted is None:
                raise ValueError("This session expired. Train the model again.")
            self.reply(region(fitted, float(body["threshold"]), grid=grid))
        except REQUEST_ERRORS as error:
            self.reply({"error": str(error)}, status=400)

    def train(self, body, grid):
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        started = perf_counter()

        def event(payload):
            self.wfile.write((json.dumps(payload) + "\n").encode())
            self.wfile.flush()

        def log(message):
            event({"log": message, "elapsed": round(perf_counter() - started, 2)})

        try:
            try:
                log("Checking training data")
                fitted = fit_model(body, progress=log)
                log("Fit complete · calculating decision regions")
                method, model, _ = fitted
                threshold = model.threshold_ if method in {"kpca", "osvm", "mcsvm"} else model.threshold
                result = region(fitted, threshold, grid=grid, progress=log)
                token = secrets.token_urlsafe(18)
                with self.server.models_lock:
                    self.server.models[token] = fitted
                    if len(self.server.models) > 8:
                        self.server.models.popitem(last=False)
                log("Training and decision regions complete")
                event({"result": dict(result, token=token, threshold=float(threshold))})
            except REQUEST_ERRORS as error:
                log(f"Training failed · {error}")
                event({"error": str(error)})
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="print the URL without opening a browser")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.models = OrderedDict()
        server.models_lock = Lock()
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Open {url} · Ctrl+C to stop", flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
