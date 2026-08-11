# Customer Segmentation Using Unsupervised Learning

**Week 4 ML Internship Project — Unsupervised Learning, Clustering & Dimensionality Reduction**

## Objective

Discover meaningful customer segments from mall customer data — without any predefined labels — using
K-Means, Hierarchical Clustering, DBSCAN, and PCA, then translate the results into actionable business
insights.

## Dataset

- **Source:** `Mall_Customers.csv` (200 rows, 5 columns)
- **Columns:** `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`
- **Quality:** no missing values, no duplicate rows, no duplicate customer IDs

## Technologies

Python, pandas, NumPy, scikit-learn, SciPy, matplotlib, seaborn

## Methodology

1. **Data inspection & cleaning** — verified data quality; no imputation or row removal was needed.
2. **EDA** — distributions, box plots by gender, correlation heatmap, and scatter relationships to
   understand feature structure before modeling.
3. **Feature selection** — `Annual Income` and `Spending Score` chosen as the primary clustering
   features (business-meaningful, continuous, near-uncorrelated). `CustomerID` excluded as a pure
   identifier; `Gender` and `Age` used only for post-hoc segment profiling, not as clustering inputs
   (justification in the notebook, Section 8).
4. **Feature scaling** — `StandardScaler` applied before any distance-based algorithm.
5. **K-Means** — K selected via Elbow Method + Silhouette Analysis (K=2–10 tested).
6. **PCA** — 2-component projection used to visually validate cluster separability.
7. **Hierarchical Clustering** — Ward linkage, dendrogram, cut to the same K as K-Means for comparison.
8. **DBSCAN** — `eps` selected via a k-distance graph + grid search (not copied from a tutorial);
   `min_samples=5`.
9. **Model comparison** — silhouette scores and qualitative trade-offs across all three algorithms.
10. **Business interpretation** — segment profiles turned into marketing-relevant descriptions, with
    dataset-supported facts kept separate from business hypotheses.

## Algorithms & Key Results

| K | Inertia (WCSS) | Silhouette Score |
|---|---:|---:|
| 2 | 269.69 | 0.3213 |
| 3 | 157.70 | 0.4666 |
| 4 | 108.92 | 0.4939 |
| **5** | **65.57** | **0.5547** |
| 6 | 55.06 | 0.5399 |
| 7 | 44.86 | 0.5281 |
| 8 | 37.23 | 0.4552 |
| 9 | 32.39 | 0.4571 |
| 10 | 29.98 | 0.4432 |

- **Final K-Means model:** K = 5, silhouette = **0.5547**, inertia = **65.57**
- **PCA:** PC1 = 50.5% variance, PC2 = 49.5% variance (2 components on a 2-feature input →
  100% cumulative variance; PCA here demonstrates rotation/visualization, not compression — see the
  notebook's honesty note in Section 11)
- **Hierarchical Clustering (Ward, K=5):** silhouette = **0.5538**; Adjusted Rand Index vs. K-Means =
  **0.9420** (near-identical partitions — strong cross-validation of the 5-segment structure)
- **DBSCAN:** data-driven `eps = 0.35`, `min_samples = 5` → **6 density clusters**, **23 noise points
  (11.5%)**, silhouette (excl. noise) = **0.5577**

### Customer Segment Profiles (K-Means, K=5)

| Cluster | Segment | Count | % of Base | Avg Age | Avg Income (k$) | Avg Spending Score |
|---|---|---:|---:|---:|---:|---:|
| 0 | Average / Standard Customers | 81 | 40.5% | 42.7 | 55.3 | 49.5 |
| 1 | Premium Customers (High Income / High Spending) | 39 | 19.5% | 32.7 | 86.5 | 82.1 |
| 2 | Impulsive Spenders (Low Income / High Spending) | 22 | 11.0% | 25.3 | 25.7 | 79.4 |
| 3 | Careful Spenders (High Income / Low Spending) | 35 | 17.5% | 41.1 | 88.2 | 17.1 |
| 4 | Budget-Conscious (Low Income / Low Spending) | 23 | 11.5% | 45.2 | 26.3 | 20.9 |

## Visualizations

The notebook includes 13 polished, labeled visualizations: feature distributions, gender box plots,
gender count plot, correlation heatmap, scatter relationships, Elbow plot, Silhouette plot, K-Means
cluster plot with centroids, PCA cluster projection, dendrogram, Hierarchical cluster plot, DBSCAN
cluster/noise plot, and the k-distance graph used to select DBSCAN's `eps`.

## Business Applications

- **Premium Customers:** loyalty programs, early access, exclusive/premium offers.
- **Careful Spenders:** high earning power but low current engagement — targeted, personalized
  promotions may unlock unrealized spend.
- **Impulsive Spenders:** value-conscious deals and loyalty-point programs.
- **Budget-Conscious:** discount-driven, value-for-money campaigns.
- **Average / Standard Customers:** broad seasonal campaigns and general loyalty programs, since this
  is the largest, most representative segment.

**Note:** these are business hypotheses derived from the income/spending statistics, not claims proven
by the dataset — this dataset contains no purchase-category or campaign-response data to validate them
directly.

## Limitations

- Small dataset (200 customers); results not validated on a held-out sample.
- Only Age, Gender, Income, and a single derived Spending Score available — no purchase history or
  channel data.
- K-Means/Hierarchical assume compact, roughly-equal-variance clusters; DBSCAN's density-uniformity
  assumption causes it to fragment the large "average" cluster differently.
- Results are somewhat sensitive to scaler choice and DBSCAN hyperparameters.
- PCA's usual dimensionality-reduction benefit isn't demonstrated here since the primary clustering
  feature set is already 2-dimensional.

## Conclusion

Elbow Method and Silhouette Analysis agree on **K=5** as the most defensible K-Means solution
(silhouette 0.5547). PCA confirms the five clusters remain visually separable after rotation.
Hierarchical Clustering, cut to K=5, produces a near-identical partition (ARI = 0.9420), independently
confirming the 5-segment structure is a real property of the data. DBSCAN offers a complementary,
noise-aware view, flagging 11.5% of customers as not cleanly belonging to any dense segment. For the
core business goal of assigning every customer to one actionable segment, **K-Means with K=5** is the
recommended model, and the resulting profiles are ready to inform differentiated marketing campaigns.

## Files in this Project

- `Customer_Segmentation_Week4.ipynb` — full, executed, Colab-compatible notebook (all 62 cells run
  with zero errors)
- `README.md` — this file
- `Mall_Customers.csv` — source dataset
- `figures/` — all 13 exported visualizations (PNG)
- `analysis/customers_with_clusters.csv` — full dataset with K-Means, Hierarchical, and DBSCAN cluster
  labels, plus PCA coordinates, appended
- `analysis/results.json` — every computed metric used throughout the notebook and README
- `INTERVIEW_PREP.md` — 15 likely interview questions with answers grounded in this project
