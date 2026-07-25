"""
cluster_assessment.py
=====================

Cluster significance assessment for the INet-CRC consensus clustering:

1. **Multiscale bootstrap resampling -> AU p-values** (pvclust-style;
   Suzuki & Shimodaira 2006, Shimodaira 2004).  `msfit_au` is an *exact*
   Python translation of pvclust's `msfit` R function (weighted least
   squares of  z = -Phi^-1(bp)  on  X = [sqrt(r), 1/sqrt(r)]  without
   intercept;  au = Phi(-(beta_v - beta_c))).
   Bootstrap replicates resample *feature columns* of each omics layer
   (relative sizes r = n'/n at multiple scales), rebuild the patient
   network with the SAME preprocessing similarity, integrate the layers
   with a fast mean-integration proxy (full INet consensus per replicate
   is computationally infeasible), re-cluster, and measure cluster
   recovery by max Jaccard >= 0.5.

2. **Permutation test (Monte Carlo cluster-significance procedure)** --
   feature-wise permutation nulls destroy patient-patient correlation
   while preserving marginal distributions; two statistics are tracked:
     (a) consensus-graph modularity of the partition (degeneracy-free:
         a one-community null partition has Q = 0 by definition),
     (b) silhouette of a k-guaranteed PAM partition.
   (A Tibshirani gap statistic was considered and dropped: in this
   standardised-cosine geometry real patients are near-orthogonal
   (mean similarity ~0.03) while random references concentrate at high
   similarity, so within-dispersion scales are incomparable and the gap
   is uninterpretable.  k is instead selected by the silhouette protocol
   + spectral eigengap + multiscale-bootstrap stability.)

The fast integration proxy (mean of percentile-thresholded layers, cut at
the consensus threshold) is used ONLY inside bootstrap/permutation
replicates; the main pipeline always uses the true INet consensus.
"""
import numpy as np
import networkx as nx
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from scipy.stats import norm, chi2
from sklearn.metrics import silhouette_score

from preprocess_microbiata import similarity_cosine
from clustering_algorithms import pam, ALL_ALGORITHMS, K_ALGORITHMS

LAYER_KEYS = ["bacteria", "enzyme", "pathway"]


# =====================================================================
# Shared replicate machinery
# =====================================================================

def threshold_similarity(sim, perc):
    """Identical thresholding to the main pipeline."""
    s = sim.copy()
    np.fill_diagonal(s, 0.0)
    tri = s[np.tril_indices_from(s, k=-1)]
    thr = np.quantile(tri, perc, method='linear')
    adj = np.where(s >= thr, s, 0.0)
    np.fill_diagonal(adj, 0.0)
    return adj


def fast_integrate(views_resampled, perc, cons_thresh):
    """Fast integration proxy: mean of percentile-thresholded cosine layers,
    cut at the consensus threshold. Returns (D, A)."""
    adjs = []
    for key in LAYER_KEYS:
        S = similarity_cosine(views_resampled[key])
        adjs.append(threshold_similarity(S, perc))
    A = np.mean(np.stack(adjs), axis=0)
    A[A < cons_thresh] = 0.0
    D = 1.0 - A
    np.fill_diagonal(D, 0.0)
    return D, A


def make_cluster_fn(method, seed=42):
    """Uniform callable cluster_fn(D, A, k) -> labels for the bake-off winner."""
    if method == 'PAM':
        return lambda D, A, k: pam(D, k)[0]
    if method == 'Ward':
        return lambda D, A, k: hierarchy.fcluster(
            hierarchy.linkage(squareform(D, checks=False), method='ward'),
            k, criterion='maxclust') - 1
    if method == 'AverageLink':
        return lambda D, A, k: hierarchy.fcluster(
            hierarchy.linkage(squareform(D, checks=False), method='average'),
            k, criterion='maxclust') - 1
    if method == 'Spectral':
        from sklearn.cluster import SpectralClustering
        return lambda D, A, k: SpectralClustering(
            n_clusters=k, affinity='precomputed', assign_labels='discretize',
            random_state=seed).fit_predict(A)
    if method in ('Louvain', 'GreedyMod', 'LabelProp'):
        fn = ALL_ALGORITHMS[method]
        return lambda D, A, k: fn(nx.from_numpy_array(A), A, D, seed=seed)
    raise ValueError(f"Unknown method '{method}'")


# =====================================================================
# 1. Multiscale bootstrap -> AU p-values
# =====================================================================

def msfit_au(bp, r, nboot, eps=0.001, min_use=3):
    """Exact Python translation of pvclust:::msfit (R).

    bp    bootstrap probabilities at scales r (same length)
    r     relative resample sizes (r = n'/n)
    nboot bootstrap replications per scale

    Returns dict with au (approximately unbiased p-value), bp (fitted BP),
    si (selective-inference p), v/c (geometry coefficients), se_au, pchi.
    Significant cluster: au >= 0.95.
    """
    bp = np.asarray(bp, dtype=float)
    r = np.asarray(r, dtype=float)
    use = (bp > eps) & (bp < 1.0 - eps)

    if use.sum() < min_use:
        val = 0.0 if bp.mean() < 0.5 else 1.0
        return {'au': val, 'bp': val, 'si': val, 'v': 0.0, 'c': 0.0,
                'se_au': 0.0, 'pchi': 1.0, 'df': 0, 'fitted': False}

    bpu, ru = bp[use], r[use]
    zz = -norm.ppf(bpu)
    vv = ((1.0 - bpu) * bpu) / (norm.pdf(zz) ** 2 * nboot)
    W = 1.0 / vv

    X = np.column_stack([np.sqrt(ru), 1.0 / np.sqrt(ru)])   # columns: v, c
    XtW = X.T * W
    beta = np.linalg.solve(XtW @ X, XtW @ zz)               # WLS, no intercept
    v_coef, c_coef = float(beta[0]), float(beta[1])

    z_au = v_coef - c_coef
    z_bp = v_coef + c_coef
    p_au = float(norm.cdf(-z_au))
    p_bp = float(norm.cdf(-z_bp))

    d0 = norm.cdf(-c_coef)
    p_si = 1.0 - norm.cdf(z_au) / d0 if d0 > 0 else 0.0
    p_si = float(np.clip(p_si, 0.0, 1.0))

    V = np.linalg.inv(XtW @ X)
    h_au = np.array([1.0, -1.0])
    vz_au = float(h_au @ V @ h_au)
    se_au = float(norm.pdf(z_au) * np.sqrt(max(vz_au, 0.0)))

    resid = zz - X @ beta
    rss = float(np.sum(resid ** 2 * W))
    df = int(use.sum() - 2)
    pchi = float(chi2.sf(rss, df)) if df > 0 else 1.0

    return {'au': p_au, 'bp': p_bp, 'si': p_si, 'v': v_coef, 'c': c_coef,
            'se_au': se_au, 'pchi': pchi, 'df': df, 'fitted': True}


def multiscale_bootstrap(views, perc, cons_thresh, orig_labels, k, cluster_fn,
                         scales=(0.3, 0.5, 0.7, 1.0, 1.4, 2.0), B=100, seed=42,
                         verbose=True):
    """Multiscale bootstrap resampling for every cluster of the original
    partition.  Returns a per-cluster table with BP(r) per scale, mean
    Jaccard recovery per scale, and the fitted AU p-value."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(orig_labels)
    clusters = [set(np.where(orig_labels == c)[0]) for c in uniq]
    n_clusters = len(clusters)

    counts = np.zeros((n_clusters, len(scales)))
    jac_sum = np.zeros((n_clusters, len(scales)))

    for si, r in enumerate(scales):
        for b in range(B):
            resampled = {}
            for key in LAYER_KEYS:
                X = views[key]
                p = X.shape[1]
                cols = rng.integers(0, p, max(2, int(round(r * p))))
                resampled[key] = X[:, cols]
            D, A = fast_integrate(resampled, perc, cons_thresh)
            try:
                bl = cluster_fn(D, A, k)
            except Exception:
                continue
            boot_clusters = [set(np.where(bl == c)[0]) for c in np.unique(bl)]
            for ci, cset in enumerate(clusters):
                best_j = 0.0
                for bs in boot_clusters:
                    union = len(cset | bs)
                    if union > 0:
                        j = len(cset & bs) / union
                        if j > best_j:
                            best_j = j
                jac_sum[ci, si] += best_j
                if best_j >= 0.5:
                    counts[ci, si] += 1
        if verbose:
            print(f"    scale r={r}: {B} replicates done")

    bp = counts / B
    mean_jac = jac_sum / B

    rows = []
    for ci in range(n_clusters):
        fit = msfit_au(bp[ci, :], list(scales), B)
        rows.append({
            'cluster': int(uniq[ci]),
            'size': len(clusters[ci]),
            'AU_pvalue': fit['au'],
            'AU_se': fit['se_au'],
            'BP_overall': float(bp[ci, list(scales).index(1.0)]) if 1.0 in scales else float(np.nan),
            'mean_jaccard_r1': float(mean_jac[ci, list(scales).index(1.0)]) if 1.0 in scales else float(np.nan),
            'v_signed_dist': fit['v'],
            'c_curvature': fit['c'],
            'fit_pchi': fit['pchi'],
            'significant_0.95': bool(fit['au'] >= 0.95),
        })
        for si, r in enumerate(scales):
            rows[-1][f'BP_r={r}'] = float(bp[ci, si])
    import pandas as pd
    return pd.DataFrame(rows), bp, mean_jac


# =====================================================================
# 2. Permutation test (Monte Carlo cluster-significance procedure)
# =====================================================================

def _modularity_of(A, labels):
    G = nx.from_numpy_array(A)
    comms = [set(np.where(labels == c)[0]) for c in np.unique(labels)]
    try:
        return nx.community.modularity(G, comms, weight='weight')
    except Exception:
        return 0.0


def permutation_test(views, perc, cons_thresh, primary_fn, k, obs_modularity,
                     obs_silhouette, B=200, seed=42, verbose=True):
    """Feature-wise permutation null: permute each feature column across
    patients (destroys between-patient correlation, keeps marginals),
    rebuild the integrated network, re-cluster, and record two statistics:

      modularity -- partition from primary_fn (graph method, degeneracy-free)
      silhouette -- PAM partition at k (always returns k clusters)

    Returns dict with null distributions and Monte Carlo p-values."""
    rng = np.random.default_rng(seed)
    null_mod, null_sil = [], []
    for b in range(B):
        perm_views = {}
        for key in LAYER_KEYS:
            X = views[key]
            Xp = X.copy()
            for j in range(Xp.shape[1]):
                rng.shuffle(Xp[:, j])
            perm_views[key] = Xp
        D, A = fast_integrate(perm_views, perc, cons_thresh)
        try:
            lab_primary = primary_fn(D, A, k)
            null_mod.append(_modularity_of(A, lab_primary))
        except Exception:
            null_mod.append(0.0)
        try:
            lab_pam = pam(D, k)[0]
            null_sil.append(silhouette_score(D, lab_pam, metric='precomputed'))
        except Exception:
            pass
        if verbose and (b + 1) % 50 == 0:
            print(f"    {b + 1}/{B} permutation replicates")

    null_mod = np.array(null_mod)
    null_sil = np.array(null_sil)
    p_mod = (np.sum(null_mod >= obs_modularity) + 1.0) / (len(null_mod) + 1.0)
    p_sil = (np.sum(null_sil >= obs_silhouette) + 1.0) / (len(null_sil) + 1.0)
    return {
        'modularity': {'null': null_mod, 'obs': obs_modularity, 'p': float(p_mod)},
        'silhouette': {'null': null_sil, 'obs': obs_silhouette, 'p': float(p_sil)},
    }
