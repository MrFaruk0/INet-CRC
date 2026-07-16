"""
Parameter Sweep for INet-CRC
Two-phase grid search to find optimal configuration.
"""
import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, 
    davies_bouldin_score, pairwise_distances
)
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import spearmanr as spr
from statsmodels.stats.multitest import multipletests
from itertools import combinations, product
from networkx.algorithms.community import louvain_communities
import os, sys, time, warnings, random, json, csv
warnings.filterwarnings('ignore')
from paths import PROJECT_ROOT, DATASET_DIR, OUTPUT_DIR
sys.path.insert(0, PROJECT_ROOT)
from inet_tool import consensus_net, density_net

# ===== PATHS & CONSTANTS =====
LAYER_NAMES = ["Enzyme", "Pathway", "Species"]
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ===== LOAD & PREPROCESS DATA (once) =====
print("=" * 70)
print("INet-CRC PARAMETER SWEEP")
print("=" * 70)
print("\nLoading dataset...")
pos_data = {}
for name in LAYER_NAMES:
    df = pd.read_csv(os.path.join(DATASET_DIR, f"{name.lower()}_all.csv"))
    pos_df = df[df['class'] == 'pos'].copy().reset_index(drop=True)
    feature_df = pos_df.drop(columns=['class'])
    log_data = np.log1p(feature_df.values)
    pos_data[name] = {'log': log_data, 'n_patients': len(pos_df), 'n_features': feature_df.shape[1]}
    print(f"  {name}: {pos_data[name]['n_patients']} patients, {pos_data[name]['n_features']} features")

N_PATIENTS = pos_data["Enzyme"]['n_patients']
combined_features = np.hstack([pos_data[n]['log'] for n in LAYER_NAMES])
print(f"  Combined features: {combined_features.shape}")

# ===== BUILD GRAPH FUNCTION =====
def build_graphs(metric, perc):
    layer_graphs, layer_adj = {}, {}
    for name in LAYER_NAMES:
        data = pos_data[name]['log']
        n = data.shape[0]
        
        if metric == 'pearson':
            sim = np.corrcoef(data); sim = np.nan_to_num(sim, nan=0.0)
        elif metric == 'cosine':
            sim = cosine_similarity(data)
        elif metric == 'spearman':
            sim = np.zeros((n, n))
            for i in range(n):
                for j in range(i, n):
                    r, _ = spr(data[i], data[j])
                    sim[i,j] = sim[j,i] = r
            sim = np.nan_to_num(sim, nan=0.0)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        np.fill_diagonal(sim, 0.0)
        thresh = np.quantile(sim[np.tril_indices_from(sim, k=-1)], perc, method='linear')
        adj = np.where(sim >= thresh, sim, 0.0)
        np.fill_diagonal(adj, 0.0)
        
        nz = adj[adj > 0]
        if len(nz) > 0 and nz.max() > nz.min():
            adj[adj > 0] = (adj[adj > 0] - nz.min()) / (nz.max() - nz.min())
        
        g = nx.Graph(); g.add_nodes_from(range(n))
        for i in range(n):
            for j in range(i+1, n):
                if adj[i,j] > 0:
                    g.add_edge(i, j, weight=float(adj[i,j]))
        layer_graphs[name] = g; layer_adj[name] = adj
    return layer_graphs, layer_adj

# ===== METRICS COMPUTATION =====
def compute_metrics(consensus_g, layer_graphs, layer_adj, primary_labels, primary_comms, feat_data):
    N = consensus_g.number_of_nodes()
    n_clusters = len(primary_comms)
    
    m = {}
    non_isolated = [n for n in range(N) if consensus_g.degree(n) > 0]
    n_iso = N - len(non_isolated)
    m['n_isolated'] = n_iso
    m['n_clusters'] = n_clusters
    m['consensus_edges'] = consensus_g.number_of_edges()
    
    # Primary internal validation
    if len(set(primary_labels[non_isolated])) > 1 and len(non_isolated) > 1:
        fc = feat_data[non_isolated, :]
        lc = primary_labels[non_isolated]
        try:
            m['silhouette'] = silhouette_score(pairwise_distances(fc, metric='cosine'), lc, 
                                               metric='precomputed', random_state=RANDOM_SEED)
        except: m['silhouette'] = np.nan
        try: m['calinski_harabasz'] = calinski_harabasz_score(fc, lc)
        except: m['calinski_harabasz'] = np.nan
        try: m['davies_bouldin'] = davies_bouldin_score(fc, lc)
        except: m['davies_bouldin'] = np.nan
    else:
        m['silhouette'] = np.nan; m['calinski_harabasz'] = np.nan; m['davies_bouldin'] = np.nan
    
    try: m['consensus_modularity'] = nx.community.modularity(consensus_g, primary_comms, weight='weight')
    except: m['consensus_modularity'] = np.nan
    
    # Coverage, Redundancy, Variety
    layer_edge_sets = {}
    for name in LAYER_NAMES:
        es = set()
        for u, v in layer_graphs[name].edges(): es.add((min(u,v), max(u,v)))
        layer_edge_sets[name] = es
    
    union_all = set.union(*layer_edge_sets.values())
    consensus_edges = set((min(u,v), max(u,v)) for u, v in consensus_g.edges())
    m['coverage'] = len(consensus_edges) / len(union_all) if len(union_all) > 0 else 0
    
    rho_vals = []
    for n1, n2 in combinations(LAYER_NAMES, 2):
        e1, e2 = layer_edge_sets[n1], layer_edge_sets[n2]
        jac = len(e1 & e2) / len(e1 | e2) if len(e1 | e2) > 0 else 0
        rho_vals.append(jac)
    m['redundancy_rho'] = np.mean(rho_vals)
    
    var_vals = []
    for name in LAYER_NAMES:
        es = layer_edge_sets[name]
        others = set.union(*[layer_edge_sets[n] for n in LAYER_NAMES if n != name])
        var_vals.append(len(es - others) / len(es) if len(es) > 0 else 0)
    m['variety_mean'] = np.mean(var_vals)
    
    # Cross-Layer CC
    all_union = set()
    for name in LAYER_NAMES:
        for u, v in layer_graphs[name].edges(): all_union.add((min(u,v), max(u,v)))
    edge_counts = [sum(1 for name in LAYER_NAMES if e in layer_edge_sets[name]) for e in all_union]
    m['cross_layer_cc'] = np.mean(edge_counts) / len(LAYER_NAMES) if edge_counts else 0
    
    # KW tests (sampled - 200 features per layer for speed)
    kw_sig = 0
    for name in LAYER_NAMES:
        data = pos_data[name]['log']
        n_feat = min(200, data.shape[1])
        indices = np.linspace(0, data.shape[1]-1, n_feat, dtype=int)
        p_vals = []
        for j in indices:
            groups = [data[primary_labels == c, j] for c in range(n_clusters)]
            groups = [g for g in groups if len(g) > 1]
            if len(groups) < 2: p_vals.append(1.0)
            else:
                try: _, p = stats.kruskal(*groups); p_vals.append(p)
                except: p_vals.append(1.0)
        reject, _, _, _ = multipletests(np.array(p_vals), alpha=0.05, method='fdr_bh')
        # Extrapolate to full feature count
        kw_sig += int(reject.sum() * data.shape[1] / n_feat)
    m['kw_sig_features'] = kw_sig
    
    # Mean adjacency modularity
    mats = [layer_adj[n] for n in LAYER_NAMES]
    mean_adj = np.mean(np.stack(mats, axis=0), axis=0)
    mean_g = nx.Graph(); mean_g.add_nodes_from(range(N))
    for i in range(N):
        for j in range(i+1, N):
            if mean_adj[i,j] > 0: mean_g.add_edge(i, j, weight=float(mean_adj[i,j]))
    try:
        mc = list(louvain_communities(mean_g, weight='weight', seed=RANDOM_SEED))
        m['mean_adj_modularity'] = nx.community.modularity(mean_g, mc, weight='weight')
    except:
        m['mean_adj_modularity'] = np.nan
    
    # Jaccard cluster distinctness
    if n_clusters > 1:
        c_profiles = []
        for c in range(n_clusters):
            c_profiles.append(feat_data[primary_labels == c, :].mean(axis=0))
        global_median = np.median(feat_data, axis=0)
        jd = []
        for i, j in combinations(range(n_clusters), 2):
            bi = (c_profiles[i] > global_median).astype(int)
            bj = (c_profiles[j] > global_median).astype(int)
            inter = (bi & bj).sum(); union = (bi | bj).sum()
            jd.append(1 - inter/union if union > 0 else 0)
        m['jaccard_cluster_distinct'] = np.mean(jd)
    else:
        m['jaccard_cluster_distinct'] = np.nan
    
    return m

# ===== PHASE 1: COARSE SWEEP (metric x perc x cons_pct) =====
print("\n" + "=" * 70)
print("PHASE 1: Coarse Sweep")
print("=" * 70)

metrics_list = ['pearson', 'cosine', 'spearman']
perc_list = [0.80, 0.85, 0.90, 0.95]
density_pcts = [25, 50]  # 25th and 50th percentile of non-zero density weights

all_results = []
config_id = 0
total_configs = len(metrics_list) * len(perc_list) * len(density_pcts)
phase1_start = time.time()

for metric in metrics_list:
    for perc in perc_list:
        # Build graphs once for this metric+perc
        print(f"\n  [{metric}] perc={perc:.2f}: Building graphs...")
        layer_graphs, layer_adj = build_graphs(metric, perc)
        
        # Compute density once
        graph_list = [layer_graphs[n] for n in LAYER_NAMES]
        d_result = density_net(graph_list)
        
        # Get consensus thresholds from density quantiles
        q_nz = d_result['quantileNo0']
        
        for dpct in density_pcts:
            cons_thresh = float(q_nz[int(dpct / 5)])  # 25->idx5, 50->idx10
            config_id += 1
            
            print(f"    Config {config_id}/{total_configs}: {metric}, perc={perc:.2f}, "
                  f"cons_pct={dpct}% (thresh={cons_thresh:.6f})...", end=" ", flush=True)
            
            t0 = time.time()
            try:
                # Consensus
                adjs = [layer_adj[n] for n in LAYER_NAMES]
                cr = consensus_net(adjs, threshold=cons_thresh, tolerance=0.1, 
                                   theta=0.04, nitermax=50, verbose=False)
                consensus_g = cr['graphConsensus']
                
                # Clustering
                comms = list(louvain_communities(consensus_g, weight='weight', seed=RANDOM_SEED))
                labels = np.zeros(N_PATIENTS, dtype=int)
                for cid, c in enumerate(comms):
                    for node in c: labels[node] = cid
                
                # Metrics
                m = compute_metrics(consensus_g, layer_graphs, layer_adj, labels, comms, combined_features)
            except Exception as e:
                m = {'error': str(e)}
            
            elapsed = time.time() - t0
            print(f"({elapsed:.0f}s)")
            
            result = {
                'config_id': config_id,
                'phase': 1,
                'metric': metric,
                'perc': perc,
                'density_pct': dpct,
                'cons_thresh': cons_thresh,
                'theta': 0.04,
            }
            result.update(m)
            all_results.append(result)
            
            # Save incrementally
            pd.DataFrame(all_results).to_csv(
                os.path.join(OUTPUT_DIR, 'tables', 'param_sweep_results.csv'), index=False)

phase1_elapsed = time.time() - phase1_start
print(f"\nPhase 1 complete: {config_id} configs in {phase1_elapsed:.0f}s ({phase1_elapsed/config_id:.0f}s avg)")

# ===== FIND TOP CONFIGS FOR PHASE 2 =====
print("\n" + "=" * 70)
print("Identifying top configs for Phase 2...")
print("=" * 70)

df = pd.DataFrame(all_results)
# Filter: no errors, <30% isolated, >=3 clusters
has_error = 'error' in df.columns
if has_error:
    valid = df[df['error'].isna()].copy()
    valid = valid[(valid['n_isolated'] < N_PATIENTS * 0.3) & (valid['n_clusters'] >= 3)].copy()
else:
    valid = df[(df['n_isolated'] < N_PATIENTS * 0.3) & (df['n_clusters'] >= 3)].copy()

if len(valid) == 0:
    print("No valid configs found in Phase 1. Using all configs.")
    valid = df[df['error'].isna()].copy()

# Composite score (normalize each metric then combine)
for col in ['silhouette', 'calinski_harabasz', 'davies_bouldin']:
    valid[col] = pd.to_numeric(valid[col], errors='coerce')

# Normalize: silhouette → higher is better, CH → higher is better, DB → lower is better
valid['norm_sil'] = (valid['silhouette'] - valid['silhouette'].min()) / (valid['silhouette'].max() - valid['silhouette'].min() + 1e-10)
valid['norm_ch'] = (valid['calinski_harabasz'] - valid['calinski_harabasz'].min()) / (valid['calinski_harabasz'].max() - valid['calinski_harabasz'].min() + 1e-10)
valid['norm_db'] = (valid['davies_bouldin'].max() - valid['davies_bouldin']) / (valid['davies_bouldin'].max() - valid['davies_bouldin'].min() + 1e-10)
valid['composite'] = valid['norm_sil'] + valid['norm_ch'] + valid['norm_db']
valid['composite'] = valid['composite'] / valid['composite'].max()  # Scale to [0,1]

# Top 3 by composite, plus best for each individual metric
top_composite = valid.nlargest(3, 'composite')
top_sil = valid.nlargest(1, 'silhouette')
top_ch = valid.nlargest(1, 'calinski_harabasz')
top_db = valid.nsmallest(1, 'davies_bouldin')

top_configs = pd.concat([top_composite, top_sil, top_ch, top_db]).drop_duplicates(subset=['metric', 'perc', 'density_pct'])

print(f"\nTop configs for Phase 2 (composite + best per metric):")
for _, row in top_configs.iterrows():
    print(f"  {row['metric']} | perc={row['perc']:.2f} | dpct={int(row['density_pct'])}% | "
          f"thr={row['cons_thresh']:.6f} | COMP={row['composite']:.4f} | "
          f"SIL={row['silhouette']:.4f} | CH={row['calinski_harabasz']:.1f} | DB={row['davies_bouldin']:.3f}")

# ===== PHASE 2: FINE TUNING =====
print("\n" + "=" * 70)
print("PHASE 2: Fine Tuning")
print("=" * 70)

theta_list = [0.02, 0.06]  # 0.04 already tested in Phase 1
density_pcts_fine = [40, 60, 75]  # 25, 50 already in Phase 1; add intermediate/extreme

# Use only the specific (metric, perc) pairs from top configs, not cartesian product
phase2_configs = list(top_configs[['metric', 'perc']].drop_duplicates().itertuples(index=False, name=None))
# Unpack: list of (metric, perc) tuples
phase2_configs = [(m, p) for m, p in phase2_configs]

total_p2 = len(phase2_configs) * len(theta_list) * len(density_pcts_fine)
p2_count = 0
phase2_start = time.time()

for metric, perc in phase2_configs:
    print(f"\n  [{metric}] perc={perc:.2f}: Building graphs...")
    layer_graphs, layer_adj = build_graphs(metric, perc)
    graph_list = [layer_graphs[n] for n in LAYER_NAMES]
    d_result = density_net(graph_list)
    q_nz = d_result['quantileNo0']
    
    for theta in theta_list:
        for dpct in density_pcts_fine:
            cons_thresh = float(q_nz[int(dpct / 5)])
            p2_count += 1
            
            print(f"    Config P2-{p2_count}/{total_p2}: {metric}, perc={perc:.2f}, "
                  f"theta={theta:.2f}, dpct={dpct}% (thresh={cons_thresh:.6f})...", end=" ", flush=True)
            
            t0 = time.time()
            try:
                adjs = [layer_adj[n] for n in LAYER_NAMES]
                cr = consensus_net(adjs, threshold=cons_thresh, tolerance=0.1,
                                   theta=theta, nitermax=50, verbose=False)
                consensus_g = cr['graphConsensus']
                
                comms = list(louvain_communities(consensus_g, weight='weight', seed=RANDOM_SEED))
                labels = np.zeros(N_PATIENTS, dtype=int)
                for cid, c in enumerate(comms):
                    for node in c: labels[node] = cid
                
                m = compute_metrics(consensus_g, layer_graphs, layer_adj, labels, comms, combined_features)
            except Exception as e:
                m = {'error': str(e)}
            
            elapsed = time.time() - t0
            print(f"({elapsed:.0f}s)")
            
            result = {
                'config_id': config_id + 1,
                'phase': 2,
                'metric': metric,
                'perc': perc,
                'density_pct': dpct,
                'cons_thresh': cons_thresh,
                'theta': theta,
        }
        result.update(m)
        all_results.append(result)
        config_id += 1
        
        pd.DataFrame(all_results).to_csv(
            os.path.join(OUTPUT_DIR, 'tables', 'param_sweep_results.csv'), index=False)

phase2_elapsed = time.time() - phase2_start
print(f"\nPhase 2 complete: {p2_count} configs in {phase2_elapsed:.0f}s")

# ===== FINAL ANALYSIS & REPORT =====
print("\n" + "=" * 70)
print("FINAL ANALYSIS & REPORT")
print("=" * 70)

df_all = pd.DataFrame(all_results)
has_error_all = 'error' in df_all.columns
if has_error_all:
    valid_all = df_all[df_all['error'].isna() & (df_all['n_isolated'] < N_PATIENTS * 0.2) & (df_all['n_clusters'] >= 3)].copy()
else:
    valid_all = df_all[(df_all['n_isolated'] < N_PATIENTS * 0.2) & (df_all['n_clusters'] >= 3)].copy()

if len(valid_all) == 0:
    if has_error_all:
        valid_all = df_all[df_all['error'].isna()].copy()
    else:
        valid_all = df_all.copy()

for col in ['silhouette', 'calinski_harabasz', 'davies_bouldin']:
    valid_all[col] = pd.to_numeric(valid_all[col], errors='coerce')

# Composite scores
v = valid_all
v['norm_sil'] = (v['silhouette'] - v['silhouette'].min()) / (v['silhouette'].max() - v['silhouette'].min() + 1e-10)
v['norm_ch'] = (v['calinski_harabasz'] - v['calinski_harabasz'].min()) / (v['calinski_harabasz'].max() - v['calinski_harabasz'].min() + 1e-10)
v['norm_db'] = (v['davies_bouldin'].max() - v['davies_bouldin']) / (v['davies_bouldin'].max() - v['davies_bouldin'].min() + 1e-10)
v['composite'] = (v['norm_sil'] + v['norm_ch'] + v['norm_db']) / 3
v['composite'] = (v['composite'] - v['composite'].min()) / (v['composite'].max() - v['composite'].min() + 1e-10)

# ===== PARETO FRONT (Silhouette, CH, DB) =====
# A config dominates another if it's better on ALL three primary metrics
pareto_mask = np.ones(len(v), dtype=bool)
primary_cols = ['silhouette', 'calinski_harabasz', 'davies_bouldin']
vals = v[primary_cols].values
for i in range(len(v)):
    if not pareto_mask[i]: continue
    for j in range(len(v)):
        if i == j: continue
        # j dominates i if: sil_j >= sil_i, CH_j >= CH_i, DB_j <= DB_i (and at least one strict)
        better_or_eq = (vals[j,0] >= vals[i,0]) & (vals[j,1] >= vals[i,1]) & (vals[j,2] <= vals[i,2])
        any_strict = (vals[j,0] > vals[i,0]) | (vals[j,1] > vals[i,1]) | (vals[j,2] < vals[i,2])
        if better_or_eq and any_strict:
            pareto_mask[i] = False
            break

v['pareto'] = pareto_mask
pareto_front = v[v['pareto']].copy()

# ===== TOP CONFIGURATIONS =====
print("\n" + "-" * 70)
print("TOP 10 CONFIGURATIONS (by composite score):")
print("-" * 70)
top10 = v.nlargest(10, 'composite')
cols_display = ['metric', 'perc', 'theta', 'density_pct', 'cons_thresh', 
                'silhouette', 'calinski_harabasz', 'davies_bouldin', 'composite',
                'consensus_modularity', 'n_isolated', 'n_clusters', 'kw_sig_features']
for rank, (_, row) in enumerate(top10.iterrows(), 1):
    print(f"  #{rank}: {row['metric']:8s} | perc={row['perc']:.2f} | theta={row['theta']:.2f} | "
          f"dpct={int(row['density_pct'])}% (thr={row['cons_thresh']:.6f})")
    print(f"        SIL={row['silhouette']:.4f} | CH={row['calinski_harabasz']:.1f} | DB={row['davies_bouldin']:.4f} | "
          f"COMP={row['composite']:.4f} | mod={row['consensus_modularity']:.4f} | "
          f"iso={int(row['n_isolated'])} | k={int(row['n_clusters'])}")

print(f"\n--- BEST BY INDIVIDUAL METRIC ---")
print(f"  Best Silhouette:  {v.loc[v['silhouette'].idxmax(), 'silhouette']:.4f} "
      f"({v.loc[v['silhouette'].idxmax(), 'metric']}, perc={v.loc[v['silhouette'].idxmax(), 'perc']:.2f}, "
      f"theta={v.loc[v['silhouette'].idxmax(), 'theta']:.2f})")
print(f"  Best CH:          {v.loc[v['calinski_harabasz'].idxmax(), 'calinski_harabasz']:.1f} "
      f"({v.loc[v['calinski_harabasz'].idxmax(), 'metric']}, perc={v.loc[v['calinski_harabasz'].idxmax(), 'perc']:.2f}, "
      f"theta={v.loc[v['calinski_harabasz'].idxmax(), 'theta']:.2f})")
print(f"  Best DB:          {v.loc[v['davies_bouldin'].idxmin(), 'davies_bouldin']:.4f} "
      f"({v.loc[v['davies_bouldin'].idxmin(), 'metric']}, perc={v.loc[v['davies_bouldin'].idxmin(), 'perc']:.2f}, "
      f"theta={v.loc[v['davies_bouldin'].idxmin(), 'theta']:.2f})")

print(f"\n--- PARETO FRONT ({pareto_front.shape[0]} configs) ---")
for _, row in pareto_front.sort_values('composite', ascending=False).iterrows():
    print(f"  {row['metric']:8s} | perc={row['perc']:.2f} | theta={row['theta']:.2f} | "
          f"SIL={row['silhouette']:.4f} | CH={row['calinski_harabasz']:.1f} | DB={row['davies_bouldin']:.4f} | "
          f"COMP={row['composite']:.4f}")

# ===== SAVE FULL RESULTS =====
# Save detailed results CSV
full_csv = os.path.join(OUTPUT_DIR, 'tables', 'param_sweep_all_ranked.csv')
all_ranked = v.sort_values('composite', ascending=False)
all_ranked.to_csv(full_csv, index=False)

# Save pareto front
pareto_csv = os.path.join(OUTPUT_DIR, 'tables', 'param_sweep_pareto_front.csv')
pareto_front.sort_values('composite', ascending=False).to_csv(pareto_csv, index=False)

# Save top 10
top10_csv = os.path.join(OUTPUT_DIR, 'tables', 'param_sweep_top10.csv')
top10.to_csv(top10_csv, index=False)

# ===== GENERATE REPORT =====
best = v.loc[v['composite'].idxmax()]
report = f"""
{'='*70}
INet-CRC PARAMETER SWEEP — FINAL REPORT
{'='*70}
Total configurations tested: {len(all_results)} ({len(v)} valid after filtering)
Phase 1 (coarse):       {df['phase'].eq(1).sum()} configs
Phase 2 (fine-tuning):  {df['phase'].eq(2).sum()} configs
Total runtime:          {phase1_elapsed + phase2_elapsed:.0f}s

--- BEST OVERALL CONFIGURATION (Composite Score) ---
  Similarity Metric:    {best['metric']}
  Percentile Threshold: {best['perc']:.2f}
  Consensus Threshold:  {best['cons_thresh']:.6f} ({int(best['density_pct'])}th percentile of density)
  Ego-Network Theta:    {best['theta']:.2f}

  Primary Metrics:
    Silhouette Score:        {best['silhouette']:.4f}
    Calinski-Harabasz Index: {best['calinski_harabasz']:.1f}
    Davies-Bouldin Index:    {best['davies_bouldin']:.4f}
    Composite Score:         {best['composite']:.4f}

  Network Metrics:
    Consensus Edges:         {int(best['consensus_edges']):,}
    Isolated Nodes:          {int(best['n_isolated'])}/{N_PATIENTS}
    Number of Clusters:      {int(best['n_clusters'])}
    Consensus Modularity:    {best['consensus_modularity']:.4f}
    Coverage:                {best['coverage']:.4f}
    Redundancy (rho):         {best['redundancy_rho']:.4f}
    Cross-Layer CC:          {best['cross_layer_cc']:.4f}
    KW Significant Features: {int(best['kw_sig_features']):,}
    Mean Adj Modularity:     {best['mean_adj_modularity']:.4f}
    Jaccard Cluster Dist:    {best['jaccard_cluster_distinct']:.4f}

--- BEST BY EACH PRIMARY METRIC ---
  Best Silhouette:  {v.loc[v['silhouette'].idxmax(), 'silhouette']:.4f} ({v.loc[v['silhouette'].idxmax(), 'metric']},  perc={v.loc[v['silhouette'].idxmax(), 'perc']:.2f}, theta={v.loc[v['silhouette'].idxmax(), 'theta']:.2f}, dpct={int(v.loc[v['silhouette'].idxmax(), 'density_pct'])}%)
  Best CH:          {v.loc[v['calinski_harabasz'].idxmax(), 'calinski_harabasz']:.1f} ({v.loc[v['calinski_harabasz'].idxmax(), 'metric']}, perc={v.loc[v['calinski_harabasz'].idxmax(), 'perc']:.2f}, theta={v.loc[v['calinski_harabasz'].idxmax(), 'theta']:.2f}, dpct={int(v.loc[v['calinski_harabasz'].idxmax(), 'density_pct'])}%)
  Best DB:          {v.loc[v['davies_bouldin'].idxmin(), 'davies_bouldin']:.4f} ({v.loc[v['davies_bouldin'].idxmin(), 'metric']}, perc={v.loc[v['davies_bouldin'].idxmin(), 'perc']:.2f}, theta={v.loc[v['davies_bouldin'].idxmin(), 'theta']:.2f}, dpct={int(v.loc[v['davies_bouldin'].idxmin(), 'density_pct'])}%)

--- PARETO FRONT ({pareto_front.shape[0]} non-dominated configs) ---"""
for _, row in pareto_front.sort_values('composite', ascending=False).iterrows():
    report += f"\n  {row['metric']:8s} | perc={row['perc']:.2f} | theta={row['theta']:.2f} | dpct={int(row['density_pct'])}% | SIL={row['silhouette']:.4f} | CH={row['calinski_harabasz']:.1f} | DB={row['davies_bouldin']:.4f} | COMP={row['composite']:.4f}"

report += f"""

--- ALL RESULTS ---
Full results:      outputs/tables/param_sweep_all_ranked.csv
Top 10:            outputs/tables/param_sweep_top10.csv
Pareto front:      outputs/tables/param_sweep_pareto_front.csv
Raw sweep (all):   outputs/tables/param_sweep_results.csv
{'='*70}
"""

print(report)
with open(os.path.join(OUTPUT_DIR, 'reports', 'param_sweep_report.txt'), 'w') as f:
    f.write(report)

print(f"\nAll results saved to {OUTPUT_DIR}")
print("PARAMETER SWEEP COMPLETE")
