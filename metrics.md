1. Silhouette score — APPLICABLE
2. Adjusted Rand Index (ARI) — APPLICABLE as cross-algorithm agreement (clustering vs clustering on the same dataset, as used by the supervisor's comparison) and as bootstrap-stability measure; not vs ground truth (none exists)
3. Normalized Mutual Information (NMI) — APPLICABLE as cross-algorithm agreement and bootstrap-stability measure; not vs ground truth (none exists)
4. Variation of Information (VI) — NOT APPLICABLE (no ground truth subtype labels)
5. Coverage — APPLICABLE
6. Redundancy (ρ) — APPLICABLE
7. Variety / Exclusivity / Homogeneity — APPLICABLE
8. Kruskal-Wallis test + Benjamini-Hochberg FDR — APPLICABLE
9. Degree-preserving null-model permutation test — APPLICABLE
10. Multiplex modularity — APPLICABLE
11. Cross-Layer (Edge) Clustering Coefficient — APPLICABLE
12. Calinski-Harabasz index — APPLICABLE
13. Davies-Bouldin index — APPLICABLE
14. Jaccard index (cluster distinctness) — APPLICABLE
15. Multiscale bootstrap resampling → AU p-values (pvclust-style, exact `msfit` translation; feature-column resampling at scales r = 0.3–2.0, B=100/scale) — APPLICABLE
16. Cophenetic correlation vs. randomized layers — APPLICABLE
17. robin-style progressive-perturbation robustness curve — APPLICABLE
18. Kaplan-Meier / log-rank survival test — NOT APPLICABLE (no survival/time-to-event data)
19. Accuracy / Matthews Correlation Coefficient vs. ground-truth subtypes — NOT APPLICABLE (no ground truth subtype labels)
20. BER / kNN / SVM classification + independent-cohort validation — NOT APPLICABLE (no ground truth labels, no independent cohort)
21. Monte Carlo permutation procedure (feature-wise permutation nulls; modularity + silhouette statistics; B=200) — APPLICABLE (cluster-significance assessment, complements [9])
