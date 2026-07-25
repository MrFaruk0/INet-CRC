"""
preprocess_microbiata.py

Common preprocessing for the Hattusha CRC microbiota dataset, shared by
crossim_build/ (CROSSIM diffusion + SVD embedding) and cmmd_build/
(cosine/pearson/spearman-similarity multiplex edge lists) -- both start
from the same raw omics tables and need the same steps before they diverge
into their own downstream pipeline:

    1. Load species_all.xlsx / enzyme_all.xlsx / pathway_all.xlsx.
       Bacterial-species, enzyme, and metabolic-pathway relative-abundance
       tables. Row index holds the class label ("pos"/"neg"), not a
       patient ID; all three files list their 1,262 samples (pos + neg)
       in identical row order (verified below), so row position is what
       matches the same patient across layers.
    2. Keep only CRC ("pos") rows, in file order -> 600 CRC patients,
       re-indexed 1..600 (each patient's node ID downstream).
    3. Per-view transform (--transform):
         tss_log (default) -- total-sum-scaling + log(x + eps)
         clr                -- centred log-ratio per sample
    4. Drop zero/low-variance features per view (--var-threshold, default
       0.0 -- zero-variance only; there's no healthy-control class left in
       the pos-only data to run ANOVA feature selection against).
    5. Per-view patient x patient similarity matrix (--method):
         cosine (default), pearson, spearman
       -> three separate (600 x 600) matrices, one per omics layer.

Usage as a library:
    from preprocess_microbiata import load_similarity_layers
    layers, idx = load_similarity_layers("microbiata/", transform="tss_log", method="cosine")
    # layers == {"bacteria": (600,600) ndarray, "enzyme": ..., "pathway": ...}
    # idx     == 0-based row indices of the 600 CRC patients in the original 1,262-row tables

Usage as a script (writes each layer's similarity matrix to .npy, mainly
for inspection -- crossim_build/build_embeddings.py and
cmmd_build/prepare_crc_networks.py call load_similarity_layers() directly
rather than shelling out to this script):
    python preprocess_microbiata.py --input-dir cmmd_build/microbiata --out-dir /tmp/layers
    python preprocess_microbiata.py --input-dir cmmd_build/microbiata --transform clr --method spearman
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

OMICS_FILES = {
    "bacteria": "species_all.xlsx",
    "enzyme": "enzyme_all.xlsx",
    "pathway": "pathway_all.xlsx",
}

LOG_PSEUDOCOUNT = 1e-6
CLR_PSEUDOCOUNT = 1e-6
TRANSFORMS = ("tss_log", "clr")
METHODS = ("cosine", "pearson", "spearman")


# ── Transforms (per sample / row) ────────────────────────────────────────────

def tss_log_transform(X: np.ndarray) -> np.ndarray:
    """Total-sum-scaling + log(x + eps), per sample."""
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    return np.log(X / row_sums + LOG_PSEUDOCOUNT)


def clr_transform(X: np.ndarray) -> np.ndarray:
    """Centred log-ratio: log(x + eps) - mean_j log(x_j + eps), per sample."""
    log_X = np.log(X + CLR_PSEUDOCOUNT)
    return log_X - log_X.mean(axis=1, keepdims=True)


TRANSFORM_FUNCS = {"tss_log": tss_log_transform, "clr": clr_transform}


# ── Similarity methods (patient x patient, from a samples x features array) ─

def similarity_cosine(X: np.ndarray) -> np.ndarray:
    """Cosine similarity on standardised features, clipped to [0, 1]."""
    X_scaled = StandardScaler().fit_transform(X)
    S = cosine_similarity(X_scaled)
    S = np.clip(S, 0, None)
    np.fill_diagonal(S, 1.0)
    return S


def similarity_pearson(X: np.ndarray) -> np.ndarray:
    """Pearson correlation across patients. Negative correlations clipped to 0."""
    S = np.corrcoef(X)
    S = np.clip(S, 0, None)
    np.fill_diagonal(S, 1.0)
    return S


def similarity_spearman(X: np.ndarray) -> np.ndarray:
    """Spearman rank correlation across patients (Pearson on rank-transformed rows)."""
    X_ranked = rankdata(X, axis=1)
    S = np.corrcoef(X_ranked)
    S = np.clip(S, 0, None)
    np.fill_diagonal(S, 1.0)
    return S


SIMILARITY_FUNCS = {
    "cosine": similarity_cosine,
    "pearson": similarity_pearson,
    "spearman": similarity_spearman,
}


# ── Loading / pos-filtering ───────────────────────────────────────────────────

def load_crc_only(xlsx_path: str):
    """
    Load one omics xlsx table and keep only CRC ("pos") patients.

    The file's row index holds the class label ("pos"/"neg"), not a
    patient ID -- returned frame is re-indexed 1..N in row order, which
    becomes each patient's node ID downstream.
    """
    df = pd.read_excel(xlsx_path, index_col=0)
    labels = df.index.astype(str).str.lower()
    df_crc = df.loc[labels == "pos"].reset_index(drop=True)
    df_crc.index = range(1, len(df_crc) + 1)
    return df_crc, labels.to_numpy()


def load_patient_features(input_dir: str, transform: str = "tss_log",
                           var_threshold: float = 0.0, verbose: bool = True):
    """
    Load all three omics views, verify matching sample order, filter to
    CRC ("pos") patients, transform, and drop low-variance features.

    Returns (views, idx):
      views -- {"bacteria": X, "enzyme": X, "pathway": X}, each
               (n_crc_patients x n_features_kept)
      idx   -- 0-based row indices of the CRC patients in the original
               (pos + neg) tables, same for all three views
    """
    if transform not in TRANSFORM_FUNCS:
        raise ValueError(f"Unknown transform '{transform}'. Choose from: {TRANSFORMS}")
    transform_fn = TRANSFORM_FUNCS[transform]

    n_patients = None
    label_sequences = []
    views = {}

    for layer_name, filename in OMICS_FILES.items():
        xlsx_path = os.path.join(input_dir, filename)
        if verbose:
            print(f"Loading {filename} ...")
        df_crc, full_labels = load_crc_only(xlsx_path)
        label_sequences.append(full_labels)

        if n_patients is None:
            n_patients = len(df_crc)
        elif len(df_crc) != n_patients:
            raise ValueError(
                f"{filename} has {len(df_crc)} CRC patients, expected {n_patients} -- "
                "the three omics tables must have matching patients in the same row "
                "order for a valid multiplex network."
            )

        X = df_crc.values.astype(np.float64)
        X = transform_fn(X)

        variances = X.var(axis=0)
        X = X[:, variances > var_threshold]
        views[layer_name] = X
        if verbose:
            print(f"  {layer_name}: {n_patients} CRC patients, {X.shape[1]} features "
                  f"after {transform} transform + variance filter (> {var_threshold})")

    # Sanity check: confirm the three source files really do list samples
    # (and therefore the pos/neg split) in the same order before trusting
    # row-position matching across layers.
    if not all((label_sequences[0] == seq).all() for seq in label_sequences[1:]):
        raise ValueError(
            "species/enzyme/pathway files do not have matching sample order -- "
            "row-position node matching across layers is not valid for this data."
        )

    idx = np.where(label_sequences[0] == "pos")[0]
    return views, idx


def load_similarity_layers(input_dir: str, transform: str = "tss_log",
                            var_threshold: float = 0.0, method: str = "cosine",
                            verbose: bool = True):
    """
    Full common pipeline: raw xlsx -> pos-filtered, transformed,
    variance-filtered features -> per-view patient x patient similarity
    matrix.

    Returns (layers, idx):
      layers -- {"bacteria": (n,n) ndarray, "enzyme": ..., "pathway": ...}
      idx    -- 0-based row indices of the CRC patients in the original
                (pos + neg) tables
    """
    if method not in SIMILARITY_FUNCS:
        raise ValueError(f"Unknown method '{method}'. Choose from: {METHODS}")
    similarity_fn = SIMILARITY_FUNCS[method]

    views, idx = load_patient_features(input_dir, transform=transform,
                                        var_threshold=var_threshold, verbose=verbose)
    layers = {}
    for layer_name, X in views.items():
        S = similarity_fn(X)
        layers[layer_name] = S
        if verbose:
            print(f"  {layer_name}: {method} similarity -> {S.shape}")
    return layers, idx


# ── CLI (standalone inspection use) ──────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", required=True,
                         help="Folder containing species_all.xlsx / enzyme_all.xlsx / pathway_all.xlsx")
    parser.add_argument("--out-dir", default=".",
                         help="Where to write <layer>_similarity.npy (default: current dir)")
    parser.add_argument("--transform", default="tss_log", choices=TRANSFORMS)
    parser.add_argument("--var-threshold", type=float, default=0.0)
    parser.add_argument("--method", default="cosine", choices=METHODS)
    args = parser.parse_args()

    layers, idx = load_similarity_layers(args.input_dir, transform=args.transform,
                                          var_threshold=args.var_threshold, method=args.method)
    os.makedirs(args.out_dir, exist_ok=True)
    for layer_name, S in layers.items():
        out_path = os.path.join(args.out_dir, f"{layer_name}_similarity.npy")
        np.save(out_path, S)
        print(f"  -> {out_path}")
    np.savetxt(os.path.join(args.out_dir, "index_patient.txt"), idx, fmt="%d")
    print(f"  -> {os.path.join(args.out_dir, 'index_patient.txt')}")


if __name__ == "__main__":
    main()
