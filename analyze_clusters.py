"""K-Means segmentation of 25,000 people by height and weight (companion script).

Usage:  python analyze_clusters.py SOCR-HeightWeight.csv

Reproduces the notebook's elbow values and 3-cluster summary, then adds checks the
notebook does not have: percentage drop in inertia, silhouette scores, stability
across random starts and the effect of scaling.
"""
import itertools
import sys

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

path = sys.argv[1] if len(sys.argv) > 1 else "SOCR-HeightWeight.csv"
df = pd.read_csv(path).drop(columns="Index")
X = StandardScaler().fit_transform(df)

inertia = {}
for k in range(1, 11):
    inertia[k] = KMeans(n_clusters=k, init="random", random_state=42, n_init=10).fit(X).inertia_
print("Inertia:", {k: round(v, 1) for k, v in inertia.items()})
print("Drop from k-1 to k (%):", {k: round(100 * (inertia[k - 1] - inertia[k]) / inertia[k - 1], 1)
                                  for k in range(2, 11)})

print("\nSilhouette score (10,000-point sample)")
for k in range(2, 7):
    labels = KMeans(n_clusters=k, init="random", random_state=42, n_init=10).fit_predict(X)
    print(f"  k={k}: {silhouette_score(X, labels, sample_size=10000, random_state=0):.3f}")

model = KMeans(n_clusters=3, init="random", random_state=42, n_init=10).fit(X)
df["Cluster"] = model.labels_
print("\nCluster summary (k=3)")
print(df.groupby("Cluster").agg(height=("Height(Inches)", "mean"), weight=("Weight(Pounds)", "mean"),
                                 count=("Cluster", "size")).round(1))

runs = [KMeans(n_clusters=3, init="random", random_state=s, n_init=1).fit(X).labels_ for s in range(10)]
print("\nStability over 10 random starts, lowest pairwise ARI:",
      round(min(adjusted_rand_score(a, b) for a, b in itertools.combinations(runs, 2)), 3))

raw = KMeans(n_clusters=3, init="random", random_state=42, n_init=10).fit(
    df[["Height(Inches)", "Weight(Pounds)"]].values)
print("Agreement of unscaled with scaled clusters (ARI):",
      round(adjusted_rand_score(model.labels_, raw.labels_), 3))
