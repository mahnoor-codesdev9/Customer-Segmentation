# Interview Preparation — Customer Segmentation Project

15 likely questions a mentor or interviewer could ask, with answers grounded in the actual results of
this project.

**1. Why unsupervised learning for this problem, rather than supervised learning?**
Because the dataset has no target label — there's no "correct" customer type given to us. The goal is
to discover the *structure* in customer income/spending behavior itself, which is exactly what
unsupervised learning (clustering) is designed for.

**2. Why did you choose clustering specifically, rather than another unsupervised technique?**
The business question — "what distinct groups of customers exist?" — is a partitioning problem.
Clustering directly groups similar customers together, which maps cleanly onto that question. PCA
alone wouldn't group anything; it's used here as a complementary visualization step.

**3. Why did you choose K-Means as your primary method?**
K-Means is fast, scales well, and produces easily interpretable centroids. It also matched the visible
structure in the EDA scatter plot — five roughly convex, similar-sized blobs — which is exactly the
shape K-Means is designed to find. Its final silhouette score (0.5547) was also the highest of the
three algorithms tested.

**4. Why did you apply feature scaling before clustering?**
K-Means, Hierarchical Clustering, and DBSCAN are all distance-based. Annual Income (roughly 15-137)
and Spending Score (1-100) are on different scales, so without scaling, Income would dominate the
distance calculation purely because its numbers are bigger — not because it's more important.
`StandardScaler` puts both features on equal footing (mean 0, std 1).

**5. How did you choose K?**
I ran K-Means for K=2 through K=10, recorded WCSS (inertia) and silhouette score for each, and plotted
both. The elbow bends around K=5, and the silhouette score independently peaks at K=5 (0.5547) — since
both methods agreed, there was no trade-off to resolve, so K=5 was the final, defensible choice.

**6. What is WCSS / inertia?**
Within-Cluster Sum of Squares — the total squared distance from each point to its assigned cluster
centroid. It always decreases as K increases (more clusters = tighter fit), which is why it's used to
find an "elbow" rather than simply minimized outright.

**7. What is the silhouette score, and how do you interpret it?**
It measures, for each point, how much closer it is to its own cluster than to the next-nearest cluster,
averaged across all points, ranging from -1 (poor clustering) to +1 (perfectly separated clusters). A
score of 0.5547 (the final K=5 K-Means result) indicates reasonably well-separated, meaningful clusters
— not overlapping noise, but not perfectly isolated either.

**8. What is PCA, and why did you use it here?**
PCA finds new orthogonal axes ordered by how much variance they explain, letting you visualize
high-dimensional data in fewer dimensions. Here it was used mainly as a visualization/validation tool —
since the primary feature set (Income, Spending Score) is already 2D, PCA didn't reduce dimensionality
in the usual sense (2 components captured 100% of variance), but it confirmed the K-Means clusters stay
visually separable after an orthogonal rotation of the feature space.

**9. Did PCA create the clusters?**
No. K-Means was run first, directly on the scaled Income/Spending features. PCA was applied afterward
purely to project and visualize those existing cluster assignments — it played no role in determining
cluster membership.

**10. What is hierarchical clustering, and how does the dendrogram work?**
It's a bottom-up method that starts with every point as its own cluster and repeatedly merges the two
closest clusters until one remains. The dendrogram records the order and distance of every merge; the
height of a horizontal cut through the tree determines how many clusters you get. I used Ward linkage,
which merges clusters in the way that minimizes the increase in within-cluster variance.

**11. What is DBSCAN, and what are `eps` and `min_samples`?**
DBSCAN groups points that are densely packed together and marks points in low-density regions as
noise, without needing K specified upfront. `eps` is the maximum distance for two points to count as
neighbors; `min_samples` is the minimum neighborhood size for a point to become a cluster "core." I
picked `min_samples=5` (a standard default for 2D data) and derived `eps` data-drivenly from a
k-distance graph, then grid-searched around that region to land on `eps=0.35`, which gave 6 clusters
and 11.5% noise.

**12. What does DBSCAN noise mean in this project?**
It means those 23 customers (11.5%) don't sit in a sufficiently dense neighborhood under the chosen
parameters — often because their income/spending combination falls in a transition zone between two of
the main segments. It is a density-based statistical label, not a fraud or risk judgment; I was careful
not to claim these customers are "anomalous" in a business sense.

**13. Which model worked best, and why?**
All three land in a similar silhouette range (~0.55), and K-Means and Hierarchical Clustering produce
nearly identical partitions (Adjusted Rand Index = 0.9420), which cross-validates the 5-segment
structure as real rather than algorithm-specific. For this dataset's business goal — assigning every
customer to exactly one actionable segment — K-Means is the most practical choice. DBSCAN would be
preferred instead if the goal shifted toward flagging ambiguous/edge-case customers rather than
exhaustive segmentation.

**14. What are the limitations of this project?**
The dataset is small (200 customers) and has only four usable attributes, with no purchase history or
channel data — so the segments describe income/spending propensity only, not actual buying behavior.
K-Means and Hierarchical Clustering both assume roughly compact, similar-sized clusters. DBSCAN's
results are sensitive to hyperparameter choice, and its density-uniformity assumption caused it to
fragment the large "average" cluster differently than K-Means did.

**15. How would you validate these segments further if given more data or time?**
I'd want purchase-category and transaction-frequency data to check whether the income/spending-based
segments actually differ in what and how often they buy — that would let the marketing hypotheses in
Section 16 be tested rather than just proposed. I'd also want more customers to check that the 5-segment
structure holds on a held-out sample, and I'd try alternative clustering validity metrics (e.g.,
Davies-Bouldin, Calinski-Harabasz) alongside silhouette score to triangulate the K choice.
