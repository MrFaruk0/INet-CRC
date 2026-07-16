"""
INet-CRC Analysis Runner
Runs the core pipeline directly (without Jupyter overhead).
"""
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, 
    davies_bouldin_score, pairwise_distances, adjusted_rand_score
)
from sklearn.metrics.pairwise import cosine_similarity
from statsmodels.stats.multitest import multipletests
from itertools import combinations
import os, sys, time, warnings, random, json
warnings.filterwarnings('ignore')
from paths import PROJECT_ROOT, DATASET_DIR, OUTPUT_DIR
sys.path.insert(0, PROJECT_ROOT)
from inet_tool import consensus_net, density_net, specific_net, jw_matrix, jaccard_all

# ===== CONFIG =====
SIMILARITY_METRIC = "pearson"
PERCENTILE_THRESHOLD = 0.90
CONSENSUS_THRESHOLD = 0.05
CONSENSUS_TOLERANCE = 0.1
CONSENSUS_THETA = 0.04
CONSENSUS_MAXITER = 50
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
LAYER_NAMES = ["Enzyme", "Pathway", "Species"]

print("=" * 60)
print("INet-CRC Analysis")
print(f"Similarity: {SIMILARITY_METRIC} | Perc: {PERCENTILE_THRESHOLD} | "
      f"ConsThresh: {CONSENSUS_THRESHOLD}")
print("=" * 60)

# ===== LOAD DATA =====
print("\n[1/10] Loading dataset...")
raw_dfs = {}
for name in LAYER_NAMES:
    path = os.path.join(DATASET_DIR, f"{name.lower()}_all.csv")
    df = pd.read_csv(path)
    raw_dfs[name] = df
    print(f"  {name}: {df.shape[0]} samples x {df.shape[1]-1} features | "
          f"Pos={int((df['class']=='pos').sum())} Neg={int((df['class']=='neg').sum())}")

# ===== FILTER POS & PREPROCESS =====
print("\n[2/10] Filtering positive samples & preprocessing...")
pos_data = {}
for name in LAYER_NAMES:
    df = raw_dfs[name]
    pos_df = df[df['class'] == 'pos'].copy().reset_index(drop=True)
    pos_df.index = [f"Patient_{i}" for i in range(len(pos_df))]
    feature_df = pos_df.drop(columns=['class'])
    log_data = np.log1p(feature_df.values)
    pos_data[name] = {'log': log_data, 'n_patients': len(pos_df), 'n_features': feature_df.shape[1]}
    print(f"  {name}: {pos_data[name]['n_patients']} patients, {pos_data[name]['n_features']} features")

N_PATIENTS = pos_data["Enzyme"]['n_patients']

# ===== BUILD NETWORKS =====
print(f"\n[3/10] Building patient similarity networks ({SIMILARITY_METRIC})...")

def build_graph(data, perc, metric):
    n = data.shape[0]
    if metric == 'pearson':
        sim = np.corrcoef(data)
        sim = np.nan_to_num(sim, nan=0.0)
    elif metric == 'cosine':
        sim = cosine_similarity(data)
    else:
        from scipy.stats import spearmanr as spr
        sim = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                r, _ = spr(data[i], data[j])
                sim[i,j] = sim[j,i] = r
        sim = np.nan_to_num(sim, nan=0.0)
    
    np.fill_diagonal(sim, 0.0)
    thresh = np.quantile(sim[np.tril_indices_from(sim, k=-1)], perc)
    adj = np.where(sim >= thresh, sim, 0.0)
    np.fill_diagonal(adj, 0.0)
    
    # Normalize non-zero to [0,1]
    nz = adj[adj > 0]
    if len(nz) > 0 and nz.max() > nz.min():
        adj[adj > 0] = (adj[adj > 0] - nz.min()) / (nz.max() - nz.min())
    
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i+1, n):
            if adj[i,j] > 0:
                g.add_edge(i, j, weight=float(adj[i,j]))
    return g, adj

layer_graphs, layer_adj = {}, {}
for name in LAYER_NAMES:
    g, adj = build_graph(pos_data[name]['log'], PERCENTILE_THRESHOLD, SIMILARITY_METRIC)
    layer_graphs[name], layer_adj[name] = g, adj
    print(f"  {name}: {g.number_of_edges():,} edges, density={nx.density(g):.4f}")

graph_list = [layer_graphs[n] for n in LAYER_NAMES]

# ===== DENSITY ANALYSIS =====
print("\n[4/10] Density network analysis...")
density_result = density_net(graph_list)
q_nz = density_result['quantileNo0']
print(f"  Non-zero weight quantiles: 50%={q_nz[10]:.4f}, 75%={q_nz[15]:.4f}, 90%={q_nz[18]:.4f}")
print(f"  Current CONSENSUS_THRESHOLD={CONSENSUS_THRESHOLD}")

# ===== CONSENSUS =====
print(f"\n[5/10] Running INet consensus algorithm...")
start_t = time.time()
adjs_for_consensus = [layer_adj[n] for n in LAYER_NAMES]
consensus_result = consensus_net(
    adjs_for_consensus, threshold=CONSENSUS_THRESHOLD,
    tolerance=CONSENSUS_TOLERANCE, theta=CONSENSUS_THETA,
    nitermax=CONSENSUS_MAXITER, verbose=True,
)
elapsed = time.time() - start_t
graph_consensus = consensus_result['graphConsensus']
comparison = consensus_result['Comparison']
similar_graphs = consensus_result['similarGraphs']

print(f"  Done in {elapsed:.1f}s | Nodes: {graph_consensus.number_of_nodes()} | "
      f"Edges: {graph_consensus.number_of_edges():,}")
n_iso = sum(1 for v in range(N_PATIENTS) if graph_consensus.degree(v) == 0)
print(f"  Isolated nodes: {n_iso}/{N_PATIENTS}")

# ===== CASE-SPECIFIC =====
print("\n[6/10] Case-specific networks...")
specific_result = specific_net(graph_list, graph_consensus)
for i, name in enumerate(LAYER_NAMES):
    pct = specific_result['percentageOfSpecificity'][i]*100
    print(f"  {name}: {specific_result['GraphsDifference'][i].number_of_edges()} specific edges ({pct:.1f}%)")

# ===== CLUSTERING =====
print("\n[7/10] Community detection (Louvain)...")
from networkx.algorithms.community import louvain_communities, label_propagation_communities
louvain_comms = list(louvain_communities(graph_consensus, weight='weight', seed=RANDOM_SEED))
louvain_labels = np.zeros(N_PATIENTS, dtype=int)
for cid, comm in enumerate(louvain_comms):
    for node in comm:
        louvain_labels[node] = cid
PRIMARY_LABELS = louvain_labels
PRIMARY_COMMS = louvain_comms
N_CLUSTERS = len(PRIMARY_COMMS)
sizes = sorted([len(c) for c in PRIMARY_COMMS], reverse=True)
print(f"  {N_CLUSTERS} clusters, sizes: {sizes}")

# Leiden simple
def leiden_simple(graph, weight='weight', seed=42):
    random.seed(seed)
    initial = louvain_communities(graph, weight=weight, seed=seed)
    refined = []
    for comm in initial:
        sub = graph.subgraph(comm)
        refined.extend(list(nx.connected_components(sub)))
    return [set(c) for c in refined]

leiden_comms = leiden_simple(graph_consensus, seed=RANDOM_SEED)
leiden_labels = np.zeros(N_PATIENTS, dtype=int)
for cid, comm in enumerate(leiden_comms):
    for node in comm:
        leiden_labels[node] = cid
print(f"  Leiden: {len(leiden_comms)} clusters")

lp_comms = list(label_propagation_communities(graph_consensus))
lp_labels = np.zeros(N_PATIENTS, dtype=int)
for cid, comm in enumerate(lp_comms):
    for node in comm:
        lp_labels[node] = cid
print(f"  LabelProp: {len(lp_comms)} clusters")

# ===== METRICS =====
print("\n[8/10] Computing metrics...")

# Combined features
combined_features = np.hstack([pos_data[n]['log'] for n in LAYER_NAMES])
non_isolated = [n for n in range(N_PATIENTS) if graph_consensus.degree(n) > 0]
feat_connected = combined_features[non_isolated, :]
labels_connected = PRIMARY_LABELS[non_isolated]

metrics = {}

# 1. Silhouette
if len(set(labels_connected)) > 1 and len(feat_connected) > 1:
    feat_dist = pairwise_distances(feat_connected, metric='cosine')
    sil = silhouette_score(feat_dist, labels_connected, metric='precomputed', random_state=RANDOM_SEED)
else:
    sil = np.nan
metrics['silhouette'] = sil
print(f"  [1] Silhouette: {sil:.4f}")

# 5. Coverage
layer_edge_sets = {}
for name in LAYER_NAMES:
    es = set()
    for u, v in layer_graphs[name].edges():
        es.add((min(u,v), max(u,v)))
    layer_edge_sets[name] = es
union_all = set.union(*layer_edge_sets.values())
consensus_edges = set()
for u, v in graph_consensus.edges():
    consensus_edges.add((min(u,v), max(u,v)))
coverage = len(consensus_edges) / len(union_all) if len(union_all) > 0 else 0
metrics['coverage'] = coverage
print(f"  [5] Coverage: {coverage:.4f}")

# 6. Redundancy (rho)
rho_vals = []
for n1, n2 in combinations(LAYER_NAMES, 2):
    e1, e2 = layer_edge_sets[n1], layer_edge_sets[n2]
    jac = len(e1 & e2) / len(e1 | e2) if len(e1 | e2) > 0 else 0
    rho_vals.append(jac)
rho = np.mean(rho_vals)
metrics['redundancy_rho'] = rho
print(f"  [6] Redundancy (rho): {rho:.4f}")

# 7. Variety
var_vals = {}
for name in LAYER_NAMES:
    es = layer_edge_sets[name]
    others = set.union(*[layer_edge_sets[n] for n in LAYER_NAMES if n != name])
    var_vals[name] = len(es - others) / len(es) if len(es) > 0 else 0
metrics['variety_mean'] = np.mean(list(var_vals.values()))
print(f"  [7] Variety (mean): {metrics['variety_mean']:.4f}")

# 8. Kruskal-Wallis + FDR
print("  [8] Kruskal-Wallis tests...")
kw_total_sig = 0
kw_details = {}
for name in LAYER_NAMES:
    data = pos_data[name]['log']
    p_vals = []
    for j in range(data.shape[1]):
        groups = [data[PRIMARY_LABELS == c, j] for c in range(N_CLUSTERS)]
        groups = [g for g in groups if len(g) > 1]
        if len(groups) < 2:
            p_vals.append(1.0)
        else:
            try:
                _, p = stats.kruskal(*groups)
                p_vals.append(p)
            except:
                p_vals.append(1.0)
    p_vals = np.array(p_vals)
    reject, p_corrected, _, _ = multipletests(p_vals, alpha=0.05, method='fdr_bh')
    n_sig = int(reject.sum())
    kw_total_sig += n_sig
    kw_details[name] = {'n_sig': n_sig, 'n_total': len(p_vals)}
    print(f"    {name}: {n_sig}/{len(p_vals)} significant (FDR<0.05)")
metrics['kw_total_significant'] = kw_total_sig

# Consensus modularity
try:
    cons_mod = nx.community.modularity(graph_consensus, PRIMARY_COMMS, weight='weight')
except:
    cons_mod = np.nan
metrics['consensus_modularity'] = cons_mod
print(f"  [-] Consensus Modularity: {cons_mod:.4f}")

# 9. Null-model permutation test
print("  [9] Null-model permutation test (50 permutations)...")
N_PERM = 50
null_mods = []
for i in range(N_PERM):
    rg = graph_consensus.copy()
    n_swaps = min(500, rg.number_of_edges() * 2)
    for _ in range(n_swaps):
        edges_list = list(rg.edges())
        if len(edges_list) < 2:
            break
        e1 = random.choice(edges_list)
        e2 = random.choice(edges_list)
        a, b = e1
        c, d = e2
        if len({a, b, c, d}) == 4:
            if not rg.has_edge(a, d) and not rg.has_edge(c, b):
                w_ab = rg[a][b].get('weight', 1.0)
                w_cd = rg[c][d].get('weight', 1.0)
                rg.remove_edge(a, b)
                rg.remove_edge(c, d)
                rg.add_edge(a, d, weight=w_ab)
                rg.add_edge(c, b, weight=w_cd)
    try:
        rc = list(louvain_communities(rg, weight='weight', seed=RANDOM_SEED+i))
        mod = nx.community.modularity(rg, rc, weight='weight')
    except:
        mod = 0.0
    null_mods.append(mod)

null_mods = np.array(null_mods)
null_p = (np.sum(null_mods >= cons_mod) + 1) / (N_PERM + 1)
metrics['null_model_p'] = null_p
print(f"    Observed modularity: {cons_mod:.4f} | Null mean: {null_mods.mean():.4f} | p={null_p:.4f}")

# 10. Multiplex modularity
mats = [layer_adj[n] for n in LAYER_NAMES]
mean_adj = np.mean(np.stack(mats, axis=0), axis=0)
mean_graph = nx.Graph()
mean_graph.add_nodes_from(range(N_PATIENTS))
for i in range(N_PATIENTS):
    for j in range(i+1, N_PATIENTS):
        if mean_adj[i,j] > 0:
            mean_graph.add_edge(i, j, weight=float(mean_adj[i,j]))
try:
    mc = list(louvain_communities(mean_graph, weight='weight', seed=RANDOM_SEED))
    mean_mod = nx.community.modularity(mean_graph, mc, weight='weight')
except:
    mean_mod = np.nan
metrics['mean_adj_modularity'] = mean_mod
print(f"  [10] Mean adjacency modularity: {mean_mod:.4f}")

# 11. Cross-layer clustering coefficient
all_edges_union = set()
for name in LAYER_NAMES:
    for u, v in layer_graphs[name].edges():
        all_edges_union.add((min(u,v), max(u,v)))
edge_layer_counts = []
for edge in all_edges_union:
    cnt = sum(1 for name in LAYER_NAMES if edge in layer_edge_sets[name])
    edge_layer_counts.append(cnt)
clcc = np.mean(edge_layer_counts) / len(LAYER_NAMES)
metrics['cross_layer_cc'] = clcc
print(f"  [11] Cross-Layer CC: {clcc:.4f}")

# 12-13. CH and DB indices
try:
    ch = calinski_harabasz_score(feat_connected, labels_connected)
except:
    ch = np.nan
try:
    db = davies_bouldin_score(feat_connected, labels_connected)
except:
    db = np.nan
metrics['calinski_harabasz'] = ch
metrics['davies_bouldin'] = db
print(f"  [12] CH: {ch:.2f} | [13] DB: {db:.4f}")

# 14. Jaccard cluster distinctness
cluster_profiles = []
for c in range(N_CLUSTERS):
    mask = PRIMARY_LABELS == c
    cluster_profiles.append(combined_features[mask, :].mean(axis=0))
global_median = np.median(combined_features, axis=0)
jaccard_dists = []
for i, j in combinations(range(N_CLUSTERS), 2):
    bi = (cluster_profiles[i] > global_median).astype(int)
    bj = (cluster_profiles[j] > global_median).astype(int)
    inter = (bi & bj).sum()
    union = (bi | bj).sum()
    jac_sim = inter / union if union > 0 else 0
    jaccard_dists.append(1 - jac_sim)
metrics['jaccard_cluster_distinctness'] = np.mean(jaccard_dists)
print(f"  [14] Jaccard Cluster Distinctness: {metrics['jaccard_cluster_distinctness']:.4f}")

# 15. Bootstrap stability
print("  [15] Bootstrap stability (100 iterations)...")
cons_adj_mat = nx.to_numpy_array(graph_consensus, weight='weight')
cons_dist = 1 - cons_adj_mat
np.fill_diagonal(cons_dist, 0)
cons_dist_cond = squareform(cons_dist, checks=False)
Z_orig = hierarchy.linkage(cons_dist_cond, method='ward')

stability_scores = {}
for k in range(2, min(10, N_PATIENTS)):
    orig_labels_k = hierarchy.fcluster(Z_orig, k, criterion='maxclust') - 1
    match_counts = 0
    n_boot = 100
    for b in range(n_boot):
        indices = np.random.choice(N_PATIENTS, size=N_PATIENTS, replace=True)
        boot_dist = cons_dist[np.ix_(indices, indices)]
        np.fill_diagonal(boot_dist, 0)
        try:
            Z_boot = hierarchy.linkage(squareform(boot_dist, checks=False), method='ward')
            boot_labels = hierarchy.fcluster(Z_boot, k, criterion='maxclust') - 1
            ari = adjusted_rand_score(orig_labels_k, boot_labels)
            match_counts += ari
        except:
            pass
    stability_scores[k] = match_counts / n_boot

best_k = max(stability_scores, key=stability_scores.get)
metrics['bootstrap_best_k'] = best_k
metrics['bootstrap_stability'] = stability_scores[best_k]
print(f"    Best k={best_k} (stability={stability_scores[best_k]:.4f}) | Louvain k={N_CLUSTERS}")

# 16. Cophenetic correlation
coph_dists = hierarchy.cophenet(Z_orig)
coph_obs, _ = stats.pearsonr(cons_dist_cond, coph_dists)
coph_random = []
for r in range(30):
    tri_idx = np.tril_indices_from(cons_adj_mat, k=-1)
    vals = cons_adj_mat[tri_idx].copy()
    np.random.shuffle(vals)
    rand_adj = np.zeros_like(cons_adj_mat)
    rand_adj[tri_idx] = vals
    rand_adj += rand_adj.T
    rand_dist = 1 - rand_adj
    np.fill_diagonal(rand_dist, 0)
    try:
        Z_rand = hierarchy.linkage(squareform(rand_dist, checks=False), method='ward')
        cd = hierarchy.cophenet(Z_rand)
        cr, _ = stats.pearsonr(squareform(rand_dist, checks=False), cd)
        coph_random.append(cr)
    except:
        pass
coph_random = np.array(coph_random)
coph_p = (np.sum(coph_random >= coph_obs) + 1) / (len(coph_random) + 1)
metrics['cophenetic_correlation'] = coph_obs
metrics['cophenetic_p'] = coph_p
print(f"  [16] Cophenetic: {coph_obs:.4f} (random mean: {coph_random.mean():.4f}, p={coph_p:.4f})")

# 17. ROBIN
print("  [17] ROBIN robustness (5% steps, 5 reps each)...")
perturb_fracs = np.arange(0.0, 0.55, 0.05)
ari_means = []
for frac in perturb_fracs:
    reps = []
    for rep in range(5):
        g_pert = graph_consensus.copy()
        edges = list(g_pert.edges())
        n_remove = int(len(edges) * frac)
        if n_remove > 0 and len(edges) > 0:
            to_remove = random.sample(edges, min(n_remove, len(edges)))
            existing = [(u,v) for (u,v) in to_remove if g_pert.has_edge(u,v)]
            if existing:
                g_pert.remove_edges_from(existing)
        try:
            cp = list(louvain_communities(g_pert, weight='weight', seed=RANDOM_SEED+rep))
            lp = np.zeros(N_PATIENTS, dtype=int)
            for cid, c in enumerate(cp):
                for node in c:
                    lp[node] = cid
            ari = adjusted_rand_score(PRIMARY_LABELS, lp)
        except:
            ari = 0.0
        reps.append(ari)
    ari_means.append(np.mean(reps))
metrics['robin_auc'] = sum((ari_means[i]+ari_means[i+1])/2 * (perturb_fracs[i+1]-perturb_fracs[i]) 
                          for i in range(len(perturb_fracs)-1))
print(f"    ROBIN AUC: {metrics['robin_auc']:.4f}")

# ===== SAVE RESULTS =====
print("\n[9/10] Saving results...")

results = {
    'config': {
        'similarity_metric': SIMILARITY_METRIC,
        'percentile_threshold': PERCENTILE_THRESHOLD,
        'consensus_threshold': CONSENSUS_THRESHOLD,
        'n_patients': N_PATIENTS,
        'n_clusters': N_CLUSTERS,
    },
    'networks': {
        name: {'edges': layer_graphs[name].number_of_edges(), 
               'density': nx.density(layer_graphs[name])}
        for name in LAYER_NAMES
    },
    'consensus': {
        'edges': graph_consensus.number_of_edges(),
        'density': nx.density(graph_consensus),
        'n_isolated': n_iso,
        'n_iterations': len(comparison) - 1,
    },
    'clusters': {
        'n_clusters': N_CLUSTERS,
        'sizes': sizes,
    },
    'metrics': metrics,
}

# Save JSON
with open(os.path.join(OUTPUT_DIR, 'reports', 'results_summary.json'), 'w') as f:
    json.dump(results, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.integer, np.floating)) else x)

# Save cluster assignments
cluster_df = pd.DataFrame({
    'PatientID': [f"Patient_{i}" for i in range(N_PATIENTS)],
    'Cluster_Louvain': louvain_labels,
    'Cluster_Leiden': leiden_labels,
    'Cluster_LabelProp': lp_labels,
})
cluster_df.to_csv(os.path.join(OUTPUT_DIR, 'tables', 'cluster_assignments.csv'), index=False)

# ===== REPORT =====
print("\n[10/10] Generating report...")
report = f"""
{'='*70}
INet-CRC ANALYSIS REPORT
{'='*70}
Config: {SIMILARITY_METRIC} | perc={PERCENTILE_THRESHOLD} | cons_thr={CONSENSUS_THRESHOLD}
Patients: {N_PATIENTS} | Isolated: {n_iso}

--- NETWORKS ---
"""
for name in LAYER_NAMES:
    report += f"  {name}: {results['networks'][name]['edges']:,} edges | d={results['networks'][name]['density']:.4f}\n"
report += f"  Consensus: {results['consensus']['edges']:,} edges | d={results['consensus']['density']:.4f}\n"
report += f"  INet iter: {results['consensus']['n_iterations']}\n"

report += f"\n--- CLUSTERING ---\n"
report += f"  Louvain: {N_CLUSTERS} clusters | sizes: {sizes}\n"
report += f"  Leiden: {len(leiden_comms)} clusters\n"
report += f"  LabelProp: {len(lp_comms)} clusters\n"

report += f"\n--- METRICS ---\n"
report += f"  [1]  Silhouette Score:         {sil:.4f}\n"
report += f"  [5]  Coverage:                 {coverage:.4f}\n"
report += f"  [6]  Redundancy (rho):          {rho:.4f}\n"
report += f"  [7]  Variety (mean):           {metrics['variety_mean']:.4f}\n"
report += f"  [8]  KW Significant features:  {kw_total_sig} total\n"
report += f"  [9]  Null-model p-value:       {null_p:.4f}\n"
report += f"  [10] Mean adjacency modularity:{mean_mod:.4f}\n"
report += f"  [11] Cross-Layer CC (CLCC):    {clcc:.4f}\n"
report += f"  [12] Calinski-Harabasz:        {ch:.2f}\n"
report += f"  [13] Davies-Bouldin:           {db:.4f}\n"
report += f"  [14] Jaccard Cluster Distinct: {metrics['jaccard_cluster_distinctness']:.4f}\n"
report += f"  [15] Bootstrap Stability:      {metrics['bootstrap_stability']:.4f} (k={best_k})\n"
report += f"  [16] Cophenetic Correlation:   {coph_obs:.4f} (p={coph_p:.4f})\n"
report += f"  [17] ROBIN AUC:                {metrics['robin_auc']:.4f}\n"
report += f"  [-] Consensus Modularity:      {cons_mod:.4f}\n"

report += f"""
NOT APPLICABLE: [2] ARI, [3] NMI, [4] VI, [18] KM, [19] ACC/MCC, [20] BER/kNN/SVM
(No ground truth subtype labels and no survival data)

{'='*70}
"""

print(report)
with open(os.path.join(OUTPUT_DIR, 'reports', 'analysis_report.txt'), 'w') as f:
    f.write(report)

print(f"\nResults saved to {OUTPUT_DIR}")
print("=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)
