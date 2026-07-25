"""
INet-CRC Parameter Optimization (v2)
====================================

Two-phase grid search for the best INet configuration under the SHARED
preprocessing pipeline (preprocess_microbiata.py) -- the same pipeline every
algorithm in the comparison project uses.

Fixed:    cosine similarity (decided a-priori as the project's metric).
Swept:    transform (tss_log | clr) x percentile threshold x consensus
          threshold (density percentile) x theta (ego-network weight).

Key efficiency insight: inside inet_tool.consensus_net the `threshold`
argument is only applied AFTER the iterative loop, to the mean of the
converged layer matrices.  So one consensus run per (transform, perc, theta)
suffices; every consensus-threshold variant is then obtained for free via
inet_tool.threshold_net on the returned similarGraphs (exactly what that
function exists for in the R package).

Scoring:  Louvain clustering on the consensus graph (fast proxy; the final
          clustering algorithm is chosen afterwards by a dedicated bake-off).
          Composite = normalised Silhouette + Calinski-Harabasz + (1 - Davies-
          Bouldin), computed in the combined feature space on non-isolated
          patients.  Validity filters: < 30% isolated nodes, >= 3 clusters.

Outputs:  outputs/tables/param_sweep_results.csv      (all configs, raw)
          outputs/tables/param_sweep_all_ranked.csv   (valid configs, ranked)
          outputs/reports/param_sweep_report.txt      (final report)
"""
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score,
    davies_bouldin_score, pairwise_distances,
)
from networkx.algorithms.community import louvain_communities
import os, sys, time, warnings, random
warnings.filterwarnings('ignore')

from paths import PROJECT_ROOT, DATASET_DIR, OUTPUT_DIR
sys.path.insert(0, PROJECT_ROOT)
from preprocess_microbiata import load_patient_features, SIMILARITY_FUNCS
from inet_tool import consensus_net, density_net, threshold_net

# ===== CONSTANTS =====
LAYER_KEYS = ["bacteria", "enzyme", "pathway"]   # preprocess_microbiata keys
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

TRANSFORMS = ["tss_log", "clr"]
PERCS_PHASE1 = [0.80, 0.85, 0.90, 0.95]
THETA_PHASE1 = 0.04
DPCTS_PHASE1 = [25, 50, 75]

THETAS_PHASE2 = [0.02, 0.04, 0.06, 0.10]
DPCTS_PHASE2 = [25, 40, 50, 60, 75]

RESULTS_CSV = os.path.join(OUTPUT_DIR, 'tables', 'param_sweep_results.csv')

# ===== PIPELINE HELPERS =====

def build_layer_adj(layers, perc):
    """Percentile-threshold a similarity matrix; keep raw weights in [0,1]
    (faithful to INet R constructionGraph: no min-max renormalisation),
    zero diagonal (no self-loops)."""
    adjs = {}
    for name in LAYER_KEYS:
        sim = layers[name].copy()
        np.fill_diagonal(sim, 0.0)
        tri = sim[np.tril_indices_from(sim, k=-1)]
        thr = np.quantile(tri, perc, method='linear')
        adj = np.where(sim >= thr, sim, 0.0)
        np.fill_diagonal(adj, 0.0)
        adjs[name] = adj
    return adjs


def evaluate_consensus(consensus_g, combined_features, n_patients):
    """Louvain proxy clustering + internal validity metrics."""
    comms = list(louvain_communities(consensus_g, weight='weight', seed=RANDOM_SEED))
    labels = np.zeros(n_patients, dtype=int)
    for cid, c in enumerate(comms):
        for node in c:
            labels[node] = cid

    non_iso = [v for v in range(n_patients) if consensus_g.degree(v) > 0]
    m = {
        'n_isolated': n_patients - len(non_iso),
        'n_clusters': len(comms),
        'n_singletons': int(sum(1 for c in comms if len(c) == 1)),
        'consensus_edges': consensus_g.number_of_edges(),
        'consensus_density': nx.density(consensus_g),
    }
    fc = combined_features[non_iso, :]
    lc = labels[non_iso]
    if len(set(lc)) > 1 and len(non_iso) > 10:
        try:
            m['silhouette'] = silhouette_score(
                pairwise_distances(fc, metric='cosine'), lc,
                metric='precomputed', random_state=RANDOM_SEED)
        except Exception:
            m['silhouette'] = np.nan
        try:
            m['calinski_harabasz'] = calinski_harabasz_score(fc, lc)
        except Exception:
            m['calinski_harabasz'] = np.nan
        try:
            m['davies_bouldin'] = davies_bouldin_score(fc, lc)
        except Exception:
            m['davies_bouldin'] = np.nan
    else:
        m['silhouette'] = m['calinski_harabasz'] = m['davies_bouldin'] = np.nan
    try:
        m['consensus_modularity'] = nx.community.modularity(
            consensus_g, comms, weight='weight')
    except Exception:
        m['consensus_modularity'] = np.nan
    return m


def run_config_set(layers, combined_features, transform, perc, theta, dpcts,
                   phase, config_id_start, all_results, n_patients):
    """One consensus run; every density-percentile threshold via threshold_net."""
    adjs = build_layer_adj(layers, perc)
    graphs = [nx.from_numpy_array(adjs[n]) for n in LAYER_KEYS]
    q_nz = density_net(graphs)['quantileNo0']
    thr = {p: float(q_nz[int(p / 5)]) for p in dpcts}

    t0 = time.time()
    cr = consensus_net([adjs[n] for n in LAYER_KEYS],
                       threshold=thr[dpcts[0]], tolerance=0.1, theta=theta,
                       nitermax=50, verbose=False)
    cons_secs = time.time() - t0
    sim_graphs = cr['similarGraphs']
    n_iter = len(cr['Comparison']) - 1
    print(f"    consensus done in {cons_secs:.0f}s ({n_iter} iters, "
          f"final JW dist {cr['Comparison'][-1]:.4f})")

    config_id = config_id_start
    for p in dpcts:
        config_id += 1
        cg = threshold_net(sim_graphs, thr[p])
        m = evaluate_consensus(cg, combined_features, n_patients)
        row = {
            'config_id': config_id, 'phase': phase,
            'transform': transform, 'metric': 'cosine', 'perc': perc,
            'theta': theta, 'density_pct': p, 'cons_thresh': thr[p],
            'inet_iters': n_iter, 'final_jw_dist': float(cr['Comparison'][-1]),
        }
        row.update(m)
        all_results.append(row)
        pd.DataFrame(all_results).to_csv(RESULTS_CSV, index=False)
        print(f"    cfg {config_id:3d} | {transform} perc={perc:.2f} theta={theta:.2f} "
              f"dpct={p:2d}% thr={thr[p]:.4f} | SIL={m['silhouette']:.4f} "
              f"CH={m['calinski_harabasz']:.1f} DB={m['davies_bouldin']:.3f} "
              f"mod={m['consensus_modularity']:.3f} iso={m['n_isolated']} "
              f"k={m['n_clusters']} sgl={m['n_singletons']}")
    return config_id


def rank_valid(all_results, n_patients, iso_frac=0.30):
    df = pd.DataFrame(all_results)
    for col in ['silhouette', 'calinski_harabasz', 'davies_bouldin']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    valid = df[(df['n_isolated'] < n_patients * iso_frac) & (df['n_clusters'] >= 3)].dropna(
        subset=['silhouette', 'calinski_harabasz', 'davies_bouldin']).copy()
    if len(valid) == 0:
        valid = df.dropna(subset=['silhouette', 'calinski_harabasz', 'davies_bouldin']).copy()
    v = valid
    v['norm_sil'] = (v['silhouette'] - v['silhouette'].min()) / (v['silhouette'].max() - v['silhouette'].min() + 1e-12)
    v['norm_ch'] = (v['calinski_harabasz'] - v['calinski_harabasz'].min()) / (v['calinski_harabasz'].max() - v['calinski_harabasz'].min() + 1e-12)
    v['norm_db'] = (v['davies_bouldin'].max() - v['davies_bouldin']) / (v['davies_bouldin'].max() - v['davies_bouldin'].min() + 1e-12)
    v['composite'] = (v['norm_sil'] + v['norm_ch'] + v['norm_db']) / 3.0
    return df, v.sort_values('composite', ascending=False)


# ===== MAIN =====
if __name__ == '__main__':
    print("=" * 74)
    print("INet-CRC PARAMETER OPTIMIZATION (v2, shared preprocessing + cosine)")
    print("=" * 74)
    t_start = time.time()
    all_results = []
    config_id = 0

    # ---------- PHASE 1: transform x perc (theta fixed) ----------
    print("\nPHASE 1: transform x percentile sweep (theta=0.04)")
    for transform in TRANSFORMS:
        print(f"\n[{transform}] loading views (one-time xlsx read)...")
        views, idx = load_patient_features(DATASET_DIR, transform=transform,
                                           var_threshold=0.0, verbose=False)
        layers = {k: SIMILARITY_FUNCS['cosine'](X) for k, X in views.items()}
        combined = np.hstack([views[k] for k in LAYER_KEYS])
        n_patients = combined.shape[0]
        print(f"  patients={n_patients}, combined features={combined.shape[1]}")
        for perc in PERCS_PHASE1:
            print(f"  [{transform}] perc={perc:.2f}:")
            config_id = run_config_set(layers, combined, transform, perc,
                                       THETA_PHASE1, DPCTS_PHASE1, 1,
                                       config_id, all_results, n_patients)

    _, ranked1 = rank_valid(all_results, n_patients)
    best1 = ranked1.iloc[0]
    print("\nPhase-1 winner:")
    print(ranked1.head(5)[['transform', 'perc', 'theta', 'density_pct',
                           'silhouette', 'calinski_harabasz', 'davies_bouldin',
                           'composite']].to_string(index=False))

    # ---------- PHASE 2: theta sweep on the winning (transform, perc) ----------
    print("\nPHASE 2: theta sweep on best (transform, perc) = "
          f"({best1['transform']}, {best1['perc']:.2f})")
    views, idx = load_patient_features(DATASET_DIR, transform=best1['transform'],
                                       var_threshold=0.0, verbose=False)
    layers = {k: SIMILARITY_FUNCS['cosine'](X) for k, X in views.items()}
    combined = np.hstack([views[k] for k in LAYER_KEYS])
    for theta in THETAS_PHASE2:
        print(f"  theta={theta:.2f}:")
        config_id = run_config_set(layers, combined, best1['transform'],
                                   float(best1['perc']), theta, DPCTS_PHASE2, 2,
                                   config_id, all_results, n_patients)

    # ---------- FINAL RANKING ----------
    df_all, ranked = rank_valid(all_results, n_patients, iso_frac=0.20)
    ranked.to_csv(os.path.join(OUTPUT_DIR, 'tables', 'param_sweep_all_ranked.csv'), index=False)
    ranked.head(10).to_csv(os.path.join(OUTPUT_DIR, 'tables', 'param_sweep_top10.csv'), index=False)

    best = ranked.iloc[0]
    total_s = time.time() - t_start

    report = f"""
{'='*74}
INet-CRC PARAMETER OPTIMIZATION v2 — FINAL REPORT
(shared preprocessing: preprocess_microbiata.py | similarity: cosine)
{'='*74}
Configurations tested: {len(all_results)} ({len(ranked)} valid after filtering)
Phase 1 (transform x perc):   {(pd.DataFrame(all_results)['phase']==1).sum()}
Phase 2 (theta fine-tuning):  {(pd.DataFrame(all_results)['phase']==2).sum()}
Total runtime: {total_s:.0f}s

--- BEST CONFIGURATION (composite score) ---
  Transform:               {best['transform']}
  Similarity:              cosine
  Percentile threshold:    {best['perc']:.2f}
  Theta (ego weight):      {best['theta']:.2f}
  Consensus threshold:     {best['cons_thresh']:.6f} ({int(best['density_pct'])}th density pct)

  Silhouette:              {best['silhouette']:.4f}
  Calinski-Harabasz:       {best['calinski_harabasz']:.1f}
  Davies-Bouldin:          {best['davies_bouldin']:.4f}
  Consensus modularity:    {best['consensus_modularity']:.4f}
  Composite:               {best['composite']:.4f}
  Consensus edges:         {int(best['consensus_edges']):,}
  Isolated nodes:          {int(best['n_isolated'])}/{n_patients}
  Clusters (Louvain):      {int(best['n_clusters'])} (singletons: {int(best['n_singletons'])})

--- TOP 10 ---
{ranked.head(10)[['transform','perc','theta','density_pct','silhouette','calinski_harabasz','davies_bouldin','consensus_modularity','composite','n_isolated','n_clusters']].to_string(index=False)}
{'='*74}
"""
    print(report)
    with open(os.path.join(OUTPUT_DIR, 'reports', 'param_sweep_report.txt'), 'w') as f:
        f.write(report)
    print("Saved: outputs/tables/param_sweep_results.csv, param_sweep_all_ranked.csv, "
          "param_sweep_top10.csv, outputs/reports/param_sweep_report.txt")
