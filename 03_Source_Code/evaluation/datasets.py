"""Verified loader for real public Mulan multi-label datasets (dense & sparse ARFF+XML)
and the RLBMLFS Health.mat benchmark.
"""
import os
import re
import hashlib
import xml.etree.ElementTree as ET
import numpy as np
from scipy.io import loadmat


def _parse_val(tok):
    tok = tok.strip()
    if tok in ("?", ""):
        return np.nan
    try:
        return float(tok)
    except ValueError:
        return None


def load_mulan_arff(arff_path, xml_path, raw=False):
    """Load a Mulan dataset from .arff + .xml into (X, Y, meta).
    Handles both dense and sparse ARFF formats, nominal/binary attributes, and missing values.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    label_names = [el.attrib["name"] for el in root.iter() if el.tag.endswith("label")]
    label_set = set(label_names)

    attrs = []
    data_lines = []
    in_data = False
    with open(arff_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if not in_data:
                if s.lower().startswith("@attribute"):
                    m = re.match(r"@attribute\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))\s+(.*)", s, re.IGNORECASE)
                    if m:
                        name = m.group(1) or m.group(2) or m.group(3)
                        atype = m.group(4).strip()
                        attrs.append((name, atype))
                elif s.lower().startswith("@data"):
                    in_data = True
            else:
                data_lines.append(s)

    n_attrs = len(attrs)
    n_samples = len(data_lines)
    is_sparse = n_samples > 0 and data_lines[0].startswith("{")

    # Map nominal values to floats per attribute
    nom_maps = {}
    for idx, (name, atype) in enumerate(attrs):
        if atype.startswith("{") and atype.endswith("}"):
            vals = [v.strip().strip("'\"") for v in atype[1:-1].split(",")]
            if name in label_set:
                # Label mapping: '1', 'true', 'yes', 'YES' -> 1.0, else 0.0
                if set(vals) == {"0", "1"}:
                    nom_maps[idx] = {"0": 0.0, "1": 1.0}
                else:
                    nom_maps[idx] = {v: (1.0 if v.lower() in ("1", "true", "yes", "y", "t") else 0.0) for v in vals}
            else:
                nom_maps[idx] = {v: float(k) for k, v in enumerate(vals)}

    data = np.zeros((n_samples, n_attrs), dtype=np.float64)
    if is_sparse:
        for i, line in enumerate(data_lines):
            inner = line[1:-1].strip()
            if not inner:
                continue
            for item in inner.split(","):
                item = item.strip()
                if not item:
                    continue
                parts = item.split(None, 1)
                j = int(parts[0])
                tok = parts[1].strip().strip("'\"")
                if j in nom_maps:
                    data[i, j] = nom_maps[j].get(tok, 0.0)
                else:
                    v = _parse_val(tok)
                    data[i, j] = 0.0 if v is None else v
    else:
        for i, line in enumerate(data_lines):
            parts = line.split(",")
            if len(parts) != n_attrs:
                continue
            for j, raw in enumerate(parts):
                tok = raw.strip().strip("'\"")
                if j in nom_maps:
                    data[i, j] = nom_maps[j].get(tok, np.nan)
                else:
                    v = _parse_val(tok)
                    data[i, j] = np.nan if v is None else v

    feat_idx = [i for i, (n, _) in enumerate(attrs) if n not in label_set]
    lab_idx = [i for i, (n, _) in enumerate(attrs) if n in label_set]

    X = data[:, feat_idx]
    Y = data[:, lab_idx]

    if raw:
        return X, (np.nan_to_num(Y, nan=0.0)>0.5).astype(np.float64), {"n_missing":int(np.isnan(X).sum()),"raw_features":int(X.shape[1]),"raw_labels":int(Y.shape[1])}

    # Missing value imputation for features (column median, computed safely)
    n_missing = int(np.isnan(X).sum())
    if n_missing > 0:
        col_med = np.nanmedian(X, axis=0)
        col_med = np.where(np.isnan(col_med), 0.0, col_med)
        r_idx, c_idx = np.where(np.isnan(X))
        X[r_idx, c_idx] = col_med[c_idx]

    Y = np.nan_to_num(Y, nan=0.0)
    Y = (Y > 0.5).astype(np.float64)

    # Remove constant features and all-zero / all-one labels
    feat_std = X.std(axis=0)
    keep_f = feat_std > 1e-12
    X = X[:, keep_f]

    lab_sum = Y.sum(axis=0)
    keep_l = (lab_sum >= 2) & (lab_sum <= n_samples - 2)
    Y = Y[:, keep_l]

    meta = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_labels": int(Y.shape[1]),
        "raw_features": int(len(feat_idx)),
        "raw_labels": int(len(lab_idx)),
        "n_missing": n_missing,
        "cardinality": float(Y.sum(axis=1).mean()) if Y.shape[1] > 0 else 0.0,
        "density": float(Y.mean()) if Y.shape[1] > 0 else 0.0,
        "is_sparse": bool(is_sparse),
    }
    return X, Y, meta


def load_health_mat(repo_dir="research_work/repos/RLBMLFS"):
    """Load the official Health.mat benchmark from the RLBMLFS repository."""
    d = loadmat(os.path.join(repo_dir, "Health.mat"))
    # Official split in RLBMLFS repo
    X_tr = d["train"][0][0].T.astype(np.float64)
    Y_tr = d["train"][0][1].T.astype(np.float64)
    X_te = d["test"][0][0].T.astype(np.float64)
    Y_te = d["test"][0][1].T.astype(np.float64)
    Y_tr = (Y_tr > 0).astype(np.float64)
    Y_te = (Y_te > 0).astype(np.float64)
    X = np.vstack([X_tr, X_te])
    Y = np.vstack([Y_tr, Y_te])
    keep_f = X.std(axis=0) > 1e-12
    X = X[:, keep_f]
    keep_l = (Y.sum(axis=0) >= 2) & (Y.sum(axis=0) <= X.shape[0] - 2)
    Y = Y[:, keep_l]
    meta = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_labels": int(Y.shape[1]),
        "raw_features": int(X_tr.shape[1]),
        "raw_labels": int(Y_tr.shape[1]),
        "n_missing": 0,
        "cardinality": float(Y.sum(axis=1).mean()),
        "density": float(Y.mean()),
        "is_sparse": True,
    }
    return X, Y, meta


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_all_datasets(data_dir="research_work/data", names=None):
    if names is None:
        names = [
            "flags", "foodtruck", "emotions", "chd-49", "water-quality",
            "cal500", "birds", "genbase", "yeast", "scene", "image", "enron"
        ]
    out = {}
    for name in names:
        ap = os.path.join(data_dir, f"{name}.arff")
        xp = os.path.join(data_dir, f"{name}.xml")
        if os.path.exists(ap) and os.path.exists(xp):
            X, Y, meta = load_mulan_arff(ap, xp)
            meta["name"] = name
            meta["source"] = f"mrapp-ke/Boomer-Datasets/{name}.arff"
            out[name] = (X, Y, meta)
    return out
