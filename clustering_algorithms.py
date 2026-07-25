"""
clustering_algorithms.py
========================

Clustering bake-off for the INet-CRC consensus network.

Algorithms (zero extra dependencies -- numpy / scipy / sklearn / networkx only):

  Graph-modularity family (choose their own k):
    - Louvain            networkx  (INet paper baseline)
    - Greedy modularity  networkx  (Clauset-Newman-Moore)
    - Label propagation  networkx  (reference; non-deterministic)

  k-parametrised family (k selected by mean silhouette on the consensus
  distance matrix -- identical, fair protocol for all):
    - PAM (k-medoids)    exact BUILD + SWAP, precomputed distances
    - Spectral           sklearn SpectralClustering, affinity = consensus adjacency
    - Ward               scipy agglomerative (Ward linkage)
    - Average linkage    scipy agglomerative (UPGMA)

Also provides:
    - merge_small_clusters      supervisor-requested min-cluster-size cleanup
    - evaluate_partition        internal validity bundle (graph + feature space)
    - bootstrap_ari             patient-resampling stability (ARI / NMI)
    - agreement_matrices        pairwise ARI / NMI between all clusterings
    - run_bakeoff               run everything, return ranked table + labels
"""
import numpy as np
import networkx as nx
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.cluster import SpectralClustering
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    pairwise_distances, adjusted_rand_score, normalized_mutual_info_score,
)
from networkx.algorithms.community import (
    louvain_communities, greedy_modularity_communities,
    label_propagation_communities,
)
import pandas as pd
import random

RANDOM_SEED = 42


# =====================================================================
# PAM (k-medoids) with precomputed distance matrix
# =====================================================================

def pam_build(D, k):
    """BUILD initialisation (Kaufman & Rousseeuw 1990): greedy medoid set
    minimising total assignment cost."""
    n = D.shape[0]
    medoids = [int(np.argmin(D.sum(axis=1)))]
    for _ in range(1, k):
        d_nearest = D[:, medoids].min(axis=1)
        # gain of candidate j = sum_i max(d_nearest_i - D_ij, 0)
        gain = (d_nearest[:, None] - D).clip(min=0).sum(axis=0)
        gain[medoids] = -np.inf
        medoids.append(int(np.argmax(gain)))
    return medoids


def pam_swap(D, medoids, max_iter=100):
    """SWAP phase: best-improvement medoid swaps until convergence."""
    n = D.shape[0]
    medoids = list(medoids)
    k = len(medoids)
    for _ in range(max_iter):
        Dm = D[:, medoids]                                   # n x k
        nearest = np.argmin(Dm, axis=1)
        d1 = Dm[np.arange(n), nearest]
        if k > 1:
            d2 = np.partition(Dm, 1, axis=1)[:, 1]           # 2nd nearest
        else:
            d2 = np.full(n, np.inf)
        base_cost = d1.sum()

        cand = np.setdiff1d(np.arange(n), medoids)
        Dh = D[:, cand]                                      # n x (n-k)

        best_delta, best_pair = -1e-9, None
        for mi in range(k):
            without = np.where(nearest == mi, d2, d1)        # cost if mi removed
            deltas = np.minimum(without[:, None], Dh).sum(axis=0) - base_cost
            j = int(np.argmin(deltas))
            if deltas[j] < best_delta:
                best_delta = float(deltas[j])
                best_pair = (mi, int(cand[j]))
        if best_pair is None:
            break
        medoids[best_pair[0]] = best_pair[1]
    return medoids


def pam(D, k):
    """Full PAM. Returns (labels, medoid_indices)."""
    medoids = pam_swap(D, pam_build(D, k))
    labels = np.argmin(D[:, medoids], axis=1)
    return labels, medoids


# =====================================================================
# Individual algorithm wrappers -> labels
# =====================================================================

def labels_from_comms(comms, n):
    labels = np.zeros(n, dtype=int)
    for cid, c in enumerate(comms):
        for node in c:
            labels[node] = cid
    return labels


def algo_louvain(G, A, D, k=None, seed=RANDOM_SEED):
    comms = list(louvain_communities(G, weight='weight', seed=seed))
    return labels_from_comms(comms, G.number_of_nodes())


def algo_greedy(G, A, D, k=None, seed=RANDOM_SEED):
    comms = list(greedy_modularity_communities(G, weight='weight'))
    return labels_from_comms(comms, G.number_of_nodes())


def algo_labelprop(G, A, D, k=None, seed=RANDOM_SEED):
    random.seed(seed)
    comms = list(label_propagation_communities(G))
    return labels_from_comms(comms, G.number_of_nodes())


def algo_pam(G, A, D, k, seed=RANDOM_SEED):
    labels, _ = pam(D, k)
    return labels


def algo_spectral(G, A, D, k, seed=RANDOM_SEED):
    sc = SpectralClustering(n_clusters=k, affinity='precomputed',
                            assign_labels='discretize', random_state=seed)
    return sc.fit_predict(A)


def algo_ward(G, A, D, k, seed=RANDOM_SEED):
    Z = hierarchy.linkage(squareform(D, checks=False), method='ward')
    return hierarchy.fcluster(Z, k, criterion='maxclust') - 1


def algo_average(G, A, D, k, seed=RANDOM_SEED):
    Z = hierarchy.linkage(squareform(D, checks=False), method='average')
    return hierarchy.fcluster(Z, k, criterion='maxclust') - 1


K_ALGORITHMS = {            # need k
    'PAM': algo_pam,
    'Spectral': algo_spectral,
    'Ward': algo_ward,
    'AverageLink': algo_average,
}
FREE_ALGORITHMS = {         # choose their own k
    'Louvain': algo_louvain,
    'GreedyMod': algo_greedy,
    'LabelProp': algo_labelprop,
}
ALL_ALGORITHMS = {**FREE_ALGORITHMS, **K_ALGORITHMS}


# =====================================================================
# k selection by silhouette on the consensus distance (uniform protocol)
# =====================================================================

def select_k_by_silhouette(algo_fn, G, A, D, k_range=range(2, 11), seed=RANDOM_SEED):
    """For every k, run algorithm and score mean silhouette (precomputed D).
    Returns (best_k, labels, scores_dict)."""
    scores, labels_by_k = {}, {}
    for k in k_range:
        try:
            labels = algo_fn(G, A, D, k, seed=seed)
            if len(set(labels)) < 2:
                scores[k] = np.nan
            else:
                scores[k] = silhouette_score(D, labels, metric='precomputed')
            labels_by_k[k] = labels
        except Exception:
            scores[k] = np.nan
    valid = {k: s for k, s in scores.items() if not np.isnan(s)}
    best_k = max(valid, key=valid.get)
    return best_k, labels_by_k[best_k], scores


def spectral_eigengap(A, k_max=10):
    """Normalised-Laplacian eigenvalue spectrum + eigengaps (diagnostic for
    spectral k)."""
    n = A.shape[0]
    deg = A.sum(axis=1)
    deg[deg <= 0] = 1e-12
    dinv = 1.0 / np.sqrt(deg)
    L = np.eye(n) - (A * dinv[:, None]) * dinv[None, :]
    eigvals = np.linalg.eigvalsh(L)
    take = eigvals[:k_max + 1]
    gaps = np.diff(take)
    return take, gaps


# =====================================================================
# Supervisor-requested min-cluster-size cleanup (kept as an experiment)
# =====================================================================

def merge_small_clusters(labels, consensus_g, feat_matrix, min_size):
    """Merge clusters smaller than min_size into the nearest large cluster
    (graph connectivity first, feature-mean correlation as fallback).
    Identical logic to the previous pipeline."""
    from collections import Counter
    labels = labels.copy()
    for _ in range(100):
        n_clusters = labels.max() + 1
        cluster_sizes = np.bincount(labels, minlength=n_clusters)
        small = np.where((cluster_sizes > 0) & (cluster_sizes < min_size))[0]
        if len(small) == 0:
            break
        cid = small[np.argmin(cluster_sizes[small])]
        members = np.where(labels == cid)[0]
        for patient in members:
            neighbors = list(consensus_g.neighbors(int(patient)))
            neighbor_clusters = [labels[nb] for nb in neighbors
                                 if labels[nb] != cid and cluster_sizes[labels[nb]] >= min_size]
            if len(neighbor_clusters) > 0:
                labels[patient] = Counter(neighbor_clusters).most_common(1)[0][0]
            else:
                large = np.where((cluster_sizes >= min_size) & (np.arange(n_clusters) != cid))[0]
                if len(large) == 0:
                    large = np.where(np.arange(n_clusters) != cid)[0]
                if len(large) > 0:
                    patient_feat = feat_matrix[patient, :]
                    best_cid, best_sim = large[0], -np.inf
                    for lc in large:
                        lc_mean = feat_matrix[labels == lc, :].mean(axis=0)
                        sim = np.corrcoef(patient_feat, lc_mean)[0, 1]
                        if not np.isnan(sim) and sim > best_sim:
                            best_sim, best_cid = sim, lc
                    labels[patient] = best_cid
    unique = np.unique(labels)
    remap = {old: new for new, old in enumerate(unique)}
    return np.array([remap[l] for l in labels])


# =====================================================================
# Evaluation
# =====================================================================

def evaluate_partition(labels, G, A, D, feats, seed=RANDOM_SEED):
    """Internal validity bundle for one partition.

    silhouette_graph    mean silhouette on consensus distance (1 - weight)
    silhouette_features mean silhouette on cosine distance of combined features
    CH / DB             feature-space Calinski-Harabasz / Davies-Bouldin
    modularity          consensus-graph modularity of the partition
    """
    n = len(labels)
    k = len(set(labels))
    sizes = sorted(np.bincount(labels).tolist(), reverse=True)
    out = {'k': k, 'sizes': sizes,
           'n_singletons': int(sum(1 for s in sizes if s == 1)),
           'min_size': int(min(sizes)), 'max_size': int(max(sizes))}

    non_iso = np.array([v for v in range(n) if G.degree(v) > 0])
    li = labels[non_iso]
    if k > 1 and len(set(li)) > 1:
        try:
            Di = D[np.ix_(non_iso, non_iso)]
            out['silhouette_graph'] = silhouette_score(Di, li, metric='precomputed')
        except Exception:
            out['silhouette_graph'] = np.nan
        try:
            F = feats[non_iso, :]
            Df = pairwise_distances(F, metric='cosine')
            out['silhouette_features'] = silhouette_score(Df, li, metric='precomputed')
            out['calinski_harabasz'] = calinski_harabasz_score(F, li)
            out['davies_bouldin'] = davies_bouldin_score(F, li)
        except Exception:
            out['silhouette_features'] = np.nan
            out['calinski_harabasz'] = np.nan
            out['davies_bouldin'] = np.nan
    else:
        out.update({'silhouette_graph': np.nan, 'silhouette_features': np.nan,
                    'calinski_harabasz': np.nan, 'davies_bouldin': np.nan})
    try:
        comms = [set(np.where(labels == c)[0]) for c in range(k)]
        out['modularity'] = nx.community.modularity(G, comms, weight='weight')
    except Exception:
        out['modularity'] = np.nan
    return out


def bootstrap_ari(labels, make_labels_fn, n_boot=50, seed=RANDOM_SEED):
    """Patient-resampling stability: resample 600 patients with replacement,
    re-cluster the resampled network/distance, ARI + NMI against the original
    labels at the sampled positions."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    aris, nmis = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            bl = make_labels_fn(idx)
            aris.append(adjusted_rand_score(labels[idx], bl))
            nmis.append(normalized_mutual_info_score(labels[idx], bl))
        except Exception:
            pass
    return (float(np.mean(aris)), float(np.std(aris)),
            float(np.mean(nmis)), float(np.std(nmis)))


def agreement_matrices(labels_dict):
    """Pairwise ARI / NMI between all clusterings (what the supervisor used to
    compare algorithms on the same dataset). Returns two labelled DataFrames."""
    names = list(labels_dict.keys())
    ari = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    nmi = ari.copy()
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if j <= i:
                continue
            ari.loc[a, b] = ari.loc[b, a] = adjusted_rand_score(labels_dict[a], labels_dict[b])
            nmi.loc[a, b] = nmi.loc[b, a] = normalized_mutual_info_score(labels_dict[a], labels_dict[b])
    return ari, nmi


# =====================================================================
# Full bake-off
# =====================================================================

def run_bakeoff(consensus_g, feats, k_range=range(2, 11), n_boot=50,
                min_cluster_sizes=(1, 5), seed=RANDOM_SEED, verbose=True):
    """Run every algorithm (+ min_cluster_size cleanup variants) on the
    consensus network. Returns (results_df, labels_dict, aux_dict)."""
    A = nx.to_numpy_array(consensus_g, weight='weight')
    D = 1.0 - A
    np.fill_diagonal(D, 0.0)
    n = A.shape[0]

    labels_raw, ksel_info = {}, {}
    rows = []

    # --- free algorithms ---
    for name, fn in FREE_ALGORITHMS.items():
        if verbose:
            print(f"  [{name}] running...")
        labels = fn(consensus_g, A, D, seed=seed)
        labels_raw[name] = labels
        ksel_info[name] = {'best_k': len(set(labels)), 'scores': None}

    # --- k-parametrised algorithms (uniform silhouette-k protocol) ---
    for name, fn in K_ALGORITHMS.items():
        if verbose:
            print(f"  [{name}] k-selection over {list(k_range)}...")
        best_k, labels, scores = select_k_by_silhouette(fn, consensus_g, A, D, k_range, seed)
        labels_raw[name] = labels
        ksel_info[name] = {'best_k': best_k, 'scores': scores}
        if verbose:
            print(f"    -> best k={best_k} (silhouette={scores[best_k]:.4f})")

    # --- evaluate (+ cleanup variants) ---
    base_labels = dict(labels_raw)   # snapshot: labels_raw grows with variants
    for name, labels in base_labels.items():
        for ms in min_cluster_sizes:
            if ms > 1:
                lab = merge_small_clusters(labels, consensus_g, feats, ms)
                tag = f"{name} (minSz={ms})"
            else:
                lab = labels
                tag = name
            ev = evaluate_partition(lab, consensus_g, A, D, feats, seed)
            stab = bootstrap_ari(lab,
                                 lambda idx, nm=name: _bootstrap_labels(nm, A, D, idx, ksel_info, seed),
                                 n_boot=n_boot, seed=seed)
            row = {'algorithm': tag, 'base_algorithm': name, 'min_cluster_size': ms,
                   'k_selected': ksel_info[name]['best_k'],
                   'stab_ari_mean': stab[0], 'stab_ari_std': stab[1],
                   'stab_nmi_mean': stab[2], 'stab_nmi_std': stab[3]}
            row.update(ev)
            rows.append(row)
            labels_raw[tag] = lab
            if verbose:
                print(f"  {tag:22s} k={ev['k']:2d} silG={ev['silhouette_graph']:.4f} "
                      f"silF={ev['silhouette_features']:.4f} CH={ev['calinski_harabasz']:.1f} "
                      f"DB={ev['davies_bouldin']:.3f} mod={ev['modularity']:.3f} "
                      f"stabARI={stab[0]:.3f} sgl={ev['n_singletons']}")

    df = pd.DataFrame(rows)
    # composite: normalise each quality axis across the table, then average
    def _norm(s, invert=False):
        s = pd.to_numeric(s, errors='coerce')
        if invert:
            s = -s
        return (s - s.min()) / (s.max() - s.min() + 1e-12)
    df['composite'] = (_norm(df['silhouette_graph']) + _norm(df['silhouette_features'])
                       + _norm(df['calinski_harabasz']) + _norm(df['davies_bouldin'], invert=True)
                       + _norm(df['modularity']) + _norm(df['stab_ari_mean'])) / 6.0
    df = df.sort_values('composite', ascending=False).reset_index(drop=True)
    return df, labels_raw, ksel_info


def _bootstrap_labels(name, A, D, idx, ksel_info, seed):
    """Re-cluster a bootstrapped (resampled-index) network with the same
    algorithm/k and return labels aligned to idx positions."""
    As = A[np.ix_(idx, idx)]
    Ds = D[np.ix_(idx, idx)]
    Gs = nx.from_numpy_array(As)
    fn = ALL_ALGORITHMS[name]
    if name in K_ALGORITHMS:
        return fn(Gs, As, Ds, ksel_info[name]['best_k'], seed)
    return fn(Gs, As, Ds, seed=seed)
