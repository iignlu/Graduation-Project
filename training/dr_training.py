"""Leak-free training and evaluation for the diabetic retinopathy model.

The data is split three ways, once, with a fixed seed:

  train       70%  the only images the model learns from
  selection   10%  picks the best epoch, nothing else
  validation  20%  scored once, after training has finished

Near-identical photographs (APTOS contains duplicates) are kept in one split.
Preprocessing is backend/preprocessing.py, the same code the app runs.
"""

import hashlib
import json
import platform
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from preprocessing import CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID, IMAGE_SIZE, preprocess  # noqa: E402

LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# --- data -------------------------------------------------------------------
def prepare_images(csv_path, image_dir, cache_dir, workers=4):
    """Preprocess every labelled image once and fingerprint it for duplicates."""
    df = pd.read_csv(csv_path, dtype={"id_code": str})
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def one(id_code):
        bgr = cv2.imread(str(Path(image_dir) / f"{id_code}.png"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing or unreadable image: {id_code}.png")
        rgb = preprocess(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cv2.imwrite(str(cache_dir / f"{id_code}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        # 256-bit difference hash: equal for copies, including re-encoded ones
        small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
        return np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()

    with ThreadPoolExecutor(workers) as pool:
        df["group"] = list(tqdm(pool.map(one, df["id_code"]), total=len(df), desc="Preprocessing"))
    return df


def make_splits(df, seed):
    """Add a stratified `split` column; images sharing a group stay together."""
    df = df.reset_index(drop=True).copy()
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for i, (_, idx) in enumerate(folds.split(df, df["diagnosis"], df["group"])):
        fold[idx] = i
    df["split"] = np.select([fold < 2, fold == 2], ["validation", "selection"], "train")
    check_disjoint(df)
    return df


def check_disjoint(df):
    """Raise if any image, or any duplicate of it, is in more than one split."""
    for column in ("id_code", "group"):
        if (df.groupby(column)["split"].nunique() > 1).any():
            raise ValueError(f"Data leakage: a {column} appears in more than one split")


class RetinopathyDataset(Dataset):
    def __init__(self, df, cache_dir):
        self.ids, self.labels = df["id_code"].tolist(), df["diagnosis"].tolist()
        self.cache_dir = Path(cache_dir)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        rgb = cv2.cvtColor(cv2.imread(str(self.cache_dir / f"{self.ids[i]}.png")), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
        return (x - MEAN) / STD, self.labels[i]


# --- training and evaluation -------------------------------------------------
def predict(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad(), torch.autocast(device, enabled=device == "cuda"):
        for x, y in loader:
            y_pred.append(model(x.to(device)).argmax(1).cpu())
            y_true.append(y)
    return torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()


def kappa(y_true, y_pred):
    return cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=range(len(LABELS)))


def fit(model, train_loader, selection_loader, train_labels, epochs, lr, device, checkpoint_path):
    """Train; keep the epoch with the best kappa on the selection split."""
    present = np.unique(train_labels)
    weights = np.zeros(len(LABELS), dtype="float32")
    weights[present] = compute_class_weight("balanced", classes=present, y=train_labels)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    history, best = [], -np.inf
    for epoch in range(1, epochs + 1):
        model.train()
        total = seen = 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total, seen = total + loss.item() * len(y), seen + len(y)
        y_true, y_pred = predict(model, selection_loader, device)
        row = {"epoch": epoch, "train_loss": total / seen,
               "selection_accuracy": accuracy_score(y_true, y_pred),
               "selection_kappa": kappa(y_true, y_pred)}
        history.append(row)
        print(row)
        score = np.nan_to_num(row["selection_kappa"], nan=-1.0)
        if score > best:
            best = score
            torch.save(model.state_dict(), checkpoint_path)
    return pd.DataFrame(history)


def bootstrap_ci(metric, y_true, y_pred, seed, rounds=2000):
    rng = np.random.default_rng(seed)
    picks = (rng.integers(0, len(y_true), len(y_true)) for _ in range(rounds))
    return [float(v) for v in np.nanpercentile([metric(y_true[i], y_pred[i]) for i in picks], [2.5, 97.5])]


def final_report(model, checkpoint_path, loader, df, history, config, out_dir, device):
    """Score the untouched validation split and write metrics.json."""
    check_disjoint(df)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    y_true, y_pred = predict(model, loader, device)
    ids = range(len(LABELS))
    split_text = df.sort_values("id_code")[["id_code", "split"]].to_csv(index=False, lineterminator="\n")
    metrics = {
        "evaluated_on": "validation split: never used for training or epoch selection",
        "images": df["split"].value_counts().to_dict(),
        "accuracy": accuracy_score(y_true, y_pred),
        "accuracy_ci95": bootstrap_ci(accuracy_score, y_true, y_pred, config["seed"]),
        "quadratic_weighted_kappa": kappa(y_true, y_pred),
        "quadratic_weighted_kappa_ci95": bootstrap_ci(kappa, y_true, y_pred, config["seed"]),
        "per_class": classification_report(y_true, y_pred, labels=ids, target_names=LABELS,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
        "best_epoch": int(history.loc[history["selection_kappa"].fillna(-1).idxmax(), "epoch"]),
        "config": config,
        "preprocessing": {"size": IMAGE_SIZE, "clahe_clip_limit": CLAHE_CLIP_LIMIT,
                          "clahe_tile_grid": CLAHE_TILE_GRID, "clahe_channels": "RGB"},
        "split_sha256": hashlib.sha256(split_text.encode()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
                     "gpu": torch.cuda.get_device_name() if device == "cuda" else None},
    }
    out_dir = Path(out_dir)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    history.to_csv(out_dir / "history.csv", index=False)
    return metrics
