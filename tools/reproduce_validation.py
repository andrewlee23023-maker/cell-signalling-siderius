"""Standalone validation scoring: no SIDERIUS, no task package, no machine-specific paths.

    python tools/reproduce_validation.py --data_dir DATA_DIR [PACKAGE_DIR ...] [--weights W.pt] [--json out.json]

DATA_DIR holds the Zenodo 10.5281/zenodo.24095146 files (validation.npz is the only one read; its md5 is
checked). Each PACKAGE_DIR is a submission package (submission.json, model.py, cfg.json, weights.pt);
default: the three packages in this repository. --weights scores a retrained weights file with the code of
the (single) given package.

Tensors come from the package's own train/lr_data.py (a copy of the task's read_npz + contact_matrix).
The metric below re-implements the task's _lr_metrics.per_dataset / aggregate:
  lr_auprc, lr_auroc  sklearn average precision / ROC AUC per dataset (datasets with 0 or all positives
                      are NaN and skipped), averaged over datasets;
  direction_accuracy  per dataset, the fraction of injected (L, R, A->B) that score higher than their
                      reverse (L, R, B->A), averaged over datasets.
Self-check: it recomputes the official contact-Spearman baseline from the tensors and requires the
official per-dataset numbers stored in results/baseline/train/ (lr_auprc 0.5603341514) to within 1e-12.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parent.parent
VALIDATION_MD5 = "c22622c3766d4b9a3b14dc9e36d0fd2b"
BASELINE = REPO / "results/baseline/train"
DEFAULT_PACKAGES = ["submissions/ensemble-noskip-explore2-v2", "submissions/ensemble-aug-both", "submission"]
KEYS = ("lr_auprc", "direction_accuracy", "lr_auroc")


def per_dataset(truth: dict, preds: dict) -> dict:
    by = defaultdict(list)
    for s in truth:
        by[s.split(":")[0]].append(s)
    out = {}
    for ds, sids in by.items():
        y = np.array([truth[s] > 0 for s in sids])
        v = np.array([preds[s] for s in sids], dtype=np.float64)
        sc = dict(zip(sids, v))
        hits = []
        for s in np.array(sids)[y]:
            l, r, a, b = s.split(":", 1)[1].split("|")
            rev = f"{ds}:{l}|{r}|{b}|{a}"
            if rev in sc:
                hits.append(sc[s] > sc[rev])
        ok = 0 < y.sum() < len(y)
        out[ds] = {
            "lr_auprc": float(average_precision_score(y, v)) if ok else float("nan"),
            "lr_auroc": float(roc_auc_score(y, v)) if ok else float("nan"),
            "direction_accuracy": float(np.mean(hits)) if hits else float("nan"),
        }
    return out


def aggregate(table: dict, key: str) -> float:
    return float(np.nanmean([d[key] for d in table.values()]))


def score(truth: dict, ids: list, scores) -> dict:
    t = per_dataset(truth, dict(zip(ids, np.asarray(scores, np.float64).tolist())))
    return {k: aggregate(t, k) for k in KEYS}


def load_module(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_validation(data_dir: Path, lr_data_py: Path):
    path = data_dir / "validation.npz"
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    if md5 != VALIDATION_MD5:
        raise SystemExit(f"{path}: md5 {md5}, expected {VALIDATION_MD5}")
    X, _, ids = load_module("lr_data", lr_data_py).load_split(str(path))
    truth = {}
    with np.load(path, allow_pickle=False) as z:
        for d in (str(v) for v in z["datasets"]):
            cols = [z[f"{d}/elig_{c}"].astype(str) for c in ("ligand", "receptor", "source", "target")]
            beta = np.nan_to_num(z[f"{d}/label_beta"].astype(np.float64))
            for i, (l, r, a, b) in enumerate(zip(*cols)):
                truth[f"{d}:{l}|{r}|{a}|{b}"] = float(beta[i])
    return X, ids, truth


def self_check(X, ids, truth) -> float:
    official = json.loads((BASELINE / "per_dataset.json").read_text())
    stored = json.loads((BASELINE / "predictions.json").read_text())
    base = np.array([spearmanr(x[0, x[4] > 0], x[1, x[4] > 0]).statistic for x in X])
    base = np.nan_to_num(base)
    dev = float(np.max(np.abs(base - np.array([stored[i] for i in ids]))))
    table = per_dataset(truth, stored)
    mdev = max(abs(table[d][k] - official[d][k]) for d in official for k in KEYS)
    if dev > 1e-9 or mdev > 1e-12:
        raise SystemExit(f"self-check FAILED: baseline tensor dev {dev:.2e}, metric dev {mdev:.2e}")
    return aggregate(table, "lr_auprc")


def predict(pkg: Path, X, weights: Path | None) -> np.ndarray:
    import torch

    m = json.loads((pkg / "submission.json").read_text())
    mod = load_module(f"pkg_{pkg.name}", pkg / m["plugin"])
    cfg = json.loads((pkg / m["plugin_config"]).read_text()) if m.get("plugin_config") else {}
    model = getattr(mod, m["symbol"])(**cfg)
    sd = torch.load(weights or pkg / m["weights"], map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()
    with torch.no_grad():
        out = [model(torch.from_numpy(X[i:i + 256])).reshape(-1) for i in range(0, len(X), 256)]
    return torch.cat(out).numpy().astype(np.float64)


def main() -> int:
    sys.dont_write_bytecode = True
    p = argparse.ArgumentParser()
    p.add_argument("packages", nargs="*", type=Path)
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    pkgs = [x.resolve() for x in a.packages] or [REPO / d for d in DEFAULT_PACKAGES]
    if a.weights and len(pkgs) != 1:
        raise SystemExit("--weights needs exactly one package")
    X, ids, truth = load_validation(a.data_dir, pkgs[0] / "train/lr_data.py")
    base = self_check(X, ids, truth)
    print(f"self-check ok: official baseline lr_auprc {base:.10f} reproduced from validation.npz")
    results = {"baseline": base}
    for pkg in pkgs:
        r = score(truth, ids, predict(pkg, X, a.weights))
        name = str(a.weights) if a.weights else str(pkg.relative_to(REPO) if pkg.is_relative_to(REPO) else pkg)
        results[name] = r
        print(f"{name}: " + ", ".join(f"{k} {r[k]:.4f}" for k in KEYS))
    if a.json:
        a.json.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
