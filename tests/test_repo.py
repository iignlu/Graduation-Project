"""Run from the repository root: python -m pytest tests"""

import hashlib
import http.server
import json
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "training")]

import model_download  # noqa: E402
from preprocessing import preprocess  # noqa: E402
from synthetic import synthetic_fundus  # noqa: E402

NOTEBOOK = ROOT / "notebook/diabetic_retinopathy_using_swin.ipynb"


# --- preprocessing ------------------------------------------------------------
def original_training_pipeline(bgr):
    """The code from the notebook that produced the shipped checkpoint."""
    mask = cv2.cvtColor(bgr, cv2.COLOR_RGB2GRAY) > 7
    if mask.any():
        bgr = np.stack([bgr[:, :, i][np.ix_(mask.any(1), mask.any(0))] for i in range(3)], -1)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.merge([clahe.apply(c) for c in cv2.split(cv2.resize(bgr, (256, 256)))])


@pytest.mark.parametrize("seed", range(3))
def test_app_preprocessing_matches_training(seed):
    rgb = np.array(synthetic_fundus(seed, 500))
    expected = original_training_pipeline(rgb[..., ::-1].copy())[..., ::-1]
    np.testing.assert_array_equal(preprocess(rgb), expected)


def test_black_image_does_not_crash():
    assert preprocess(np.zeros((50, 60, 3), "uint8")).shape == (256, 256, 3)


def test_space_copy_is_identical():
    assert (ROOT / "backend/preprocessing.py").read_bytes() == (ROOT / "space/preprocessing.py").read_bytes()


# --- checkpoint download --------------------------------------------------------
@pytest.fixture
def server():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(404 if self.path == "/missing" else 200)
            self.send_header("Content-Type", "text/html" if self.path == "/html" else "application/octet-stream")
            self.end_headers()
            self.wfile.write(b"weights")

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


GOOD = hashlib.sha256(b"weights").hexdigest()


def test_download_ok(server, tmp_path):
    path = tmp_path / "m.pt"
    model_download.ensure_checkpoint(str(path), server + "/file", GOOD)
    assert path.read_bytes() == b"weights"


@pytest.mark.parametrize("route, sha, message", [
    ("/html", GOOD, "web page"), ("/file", "0" * 64, "failed verification"), ("/missing", GOOD, "Could not download"),
])
def test_bad_download_leaves_nothing_behind(server, tmp_path, route, sha, message):
    with pytest.raises(model_download.CheckpointError, match=message):
        model_download.ensure_checkpoint(str(tmp_path / "m.pt"), server + route, sha)
    assert not list(tmp_path.iterdir())


def test_existing_wrong_file_is_reported_not_overwritten(tmp_path):
    path = tmp_path / "m.pt"
    path.write_text("<html>")
    with pytest.raises(model_download.CheckpointError, match="not the expected checkpoint"):
        model_download.ensure_checkpoint(str(path), "http://unused", GOOD)
    assert path.read_text() == "<html>"


# --- training split ---------------------------------------------------------------
def test_splits_are_disjoint_reproducible_and_keep_duplicates_together():
    pytest.importorskip("timm")
    pd = pytest.importorskip("pandas")
    dr = pytest.importorskip("dr_training")
    df = pd.DataFrame({"id_code": [f"i{n}" for n in range(1000)],
                       "diagnosis": [n % 5 for n in range(1000)],
                       "group": [f"g{n % 900}" for n in range(1000)]})
    a = dr.make_splits(df, 42)
    assert a["split"].equals(dr.make_splits(df, 42)["split"])
    assert a.groupby("group")["split"].nunique().max() == 1
    share = a["split"].value_counts(normalize=True)
    assert abs(share["validation"] - 0.2) < 0.03 and abs(share["selection"] - 0.1) < 0.03
    a.loc[a["split"].eq("train").idxmax(), ["group", "split"]] = [a.loc[a["split"].eq("validation"), "group"].iloc[0], "train"]
    with pytest.raises(ValueError, match="leakage"):
        dr.check_disjoint(a)


def test_notebook_has_no_embedded_images_and_trains_on_train_split_only():
    nb = json.loads(NOTEBOOK.read_text())
    assert "image/" not in json.dumps([c.get("outputs", []) for c in nb["cells"]])
    source = "".join("".join(c["source"]) for c in nb["cells"])
    assert "DataLoader(train_dataset" in source and "full_dataset" not in source
