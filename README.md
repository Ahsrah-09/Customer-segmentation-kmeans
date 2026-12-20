# Customer Segmentation with K-Means Clustering

Group **25,000 people by height and weight** with K-Means clustering (scikit-learn) and interpret the groups as body-size segments, the kind of segmentation a clothing seller could use for sizing. The notebook scales the features, chooses the number of clusters with the elbow method, trains K-Means and summarises each cluster.

> The notebook is titled "Customer Segmentation", but the data contains no customers, purchases or demographics, only height and weight. The clusters are body-size groups.

## Dataset

`SOCR-HeightWeight.csv`: 25,000 rows, 3 columns, no missing values or duplicates.

| Column | Description |
|---|---|
| `Index` | Row number (dropped) |
| `Height(Inches)` | 60.3 to 75.2, mean 68.0 |
| `Weight(Pounds)` | 78.0 to 170.9, mean 127.1 |

Height and weight are positively correlated (r = 0.50).

## What the notebook does

1. Loads the data, drops `Index`, checks shape, types, missing values and statistics.
2. Plots the raw scatter of height against weight.
3. **Scales** both features with `StandardScaler`, so weight (larger numbers) does not dominate the distance.
4. Runs the **elbow method** for k = 1 to 10 and picks **k = 3**.
5. Trains K-Means (`init="random"`, `n_init=10`, `random_state=42`) and plots the clusters with centroids in the original units.
6. Summarises each cluster.

## Results from the notebook

| Cluster | Avg height (in) | Avg weight (lb) | People |
|---|---|---|---|
| 0 (small) | 66.0 | 114.5 | 6,594 |
| 2 (medium) | 67.9 | 127.0 | 11,461 |
| 1 (large) | 70.0 | 139.2 | 6,945 |

The inertia values for k = 1 to 10 match the notebook exactly (50,000 down to 6,926.9).

![Clusters](assets/clusters.png)

## Extra checks (not in the notebook)

These are my own checks from `analyze_clusters.py`.

| Check | Result |
|---|---|
| Is there an elbow? | **No sharp bend.** Each extra cluster cuts inertia by 48%, 25%, 22%, 16%, 16%, 12%... in a smooth decline, so k = 3 is a judgement call |
| Silhouette score | k = 2: **0.400** (highest), k = 3: 0.325, k = 4: 0.337 |
| Stability | 10 random starts give nearly the same clusters (lowest agreement 0.91) |
| Is scaling needed? | Yes: unscaled clusters agree with scaled ones only 0.35 (adjusted Rand index) |
| Do clusters overlap? | Yes: height ranges are 60.3 to 70.0 in (small) and 65.3 to 75.2 in (large) |

The silhouette scores are low because height and weight form **one continuous cloud** with no gaps (skewness near 0), so K-Means slices it into bands rather than finding natural groups. The three groups are still useful as Small, Medium and Large size bands, but they are not distinct populations.

![Elbow and silhouette](assets/elbow_silhouette.png)

## Known issues in the original notebook

- **The elbow is not clear.** The notebook says K = 3 is optimal, but the inertia falls smoothly and the silhouette score is higher at k = 2. Both k = 2 and k = 3 are defensible; the choice should be explained by the use case.
- **"Distinct diagonal bands" overstates the result.** The clusters touch and overlap, since K-Means cuts a single cloud. The same notebook notes there is "no obvious visual separation".
- **Title does not match the data.** There are no customers, only physical measurements.
- **Plot description is wrong.** The text mentions black X centroid markers, but the code draws yellow ones.
- **Small things:** the leftover comment `# update this based on your elbow plot`, the variable name `Kmeans` for a number, the non-default `init="random"` (k-means++ gives the same result: agreement 0.98), `s=60` markers that overplot 25,000 points, and a Colab path `/content/1783593630955-SOCR-HeightWeight.csv`.

## How to run

```bash
git clone https://github.com/<your-username>/customer-segmentation-kmeans.git
cd customer-segmentation-kmeans
pip install -r requirements.txt
python analyze_clusters.py SOCR-HeightWeight.csv
jupyter notebook "Customer_Segmentation(Kmeans_Clustering).ipynb"
```

## Files

| File | Purpose |
|---|---|
| `Customer_Segmentation(Kmeans_Clustering).ipynb` | Original notebook (from the Skillit repository) |
| `analyze_clusters.py` | Reproduces the notebook and runs the extra checks |
| `Project_Report.pdf` | Project report |
| `assets/` | Charts used in this README |

## License

MIT
