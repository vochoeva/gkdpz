
# ==============================================================
# COMPARISON OF UNSUPERVISED CLASSIFICATION ALGORITHMS
# ==============================================================

# Course: Geoinformatics
# Institution: Faculty of Science, Charles University
# Authors: Hana Struňáková, Eva Vochozková
# Date: 13.12.2026

# Description:
# Comparison of K-means and DBSCAN clustering algorithms
# using synthetic 2D and 3D datasets. The experiments evaluate
# the effects of cluster shape, feature selection, initialization
# and the number of clusters. The DBSCAN eps values are verified
# with a k-distance graph and the sensitivity of DBSCAN to eps is tested.

# --------------------------------------------------------------
# Libraries and references
# --------------------------------------------------------------

# HARRIS, C. R., MILLMAN, K. J., VAN DER WALT, S. J. et al. (2020):
# Array programming with NumPy. Nature, 585, 357–362.
# https://doi.org/10.1038/s41586-020-2649-2

# HUNTER, J. D. (2007): Matplotlib: A 2D Graphics Environment.
# Computing in Science & Engineering, 9, 3, 90–95.
# https://doi.org/10.1109/MCSE.2007.55

# PEDREGOSA, F., VAROQUAUX, G., GRAMFORT, A. et al. (2011):
# Scikit-learn: Machine Learning in Python.
# Journal of Machine Learning Research, 12, 2825–2830.
# https://www.jmlr.org/papers/v12/pedregosa11a.html

# SCIKIT-LEARN (n.d.): Clustering and API documentation.
# https://scikit-learn.org/stable/modules/clustering.html
# https://scikit-learn.org/stable/api/index.html
# (Accessed 13 December 2026).

# --------------------------------------------------------------
# AI use declaration

# OpenAI ChatGPT was used during the development of this script
# to assist with experimental design, debugging and code and syntax. 
# The authors have verified the results and are responsible for the final content
# ==============================================================


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors


# ==================================================
# 1. Synthetic datasets
# ==================================================

# Dataset A - Three compact, well-separated 2D clusters.
centers_A = [(2, 2), (8, 3), (5, 8)]
X_A, y_A = make_blobs(n_samples=300, centers=centers_A,
                      cluster_std=0.6, random_state=42)

# Dataset B - Two interleaving half circles with Gaussian noise.
X_B, y_B = make_moons(n_samples=300, noise=0.05, random_state=42)

# Dataset C - Three 3D clusters. The first two overlap in 2D.
centers_C = [(2, 2, 2), (2, 2, 8), (8, 3, 5)]
X_C, y_C = make_blobs(n_samples=300, centers=centers_C,
                      cluster_std=0.6, random_state=42)

# Exclude the third feature without changing the reference labels.
X_C_2D = X_C[:, :2]


# ==================================================
# 2. Visualization functions
# ==================================================

def plot_2d(X, title, labels=None, centroids=None):
    """Plot 2D input data, reference labels or clustering results."""
    plt.figure(figsize=(7, 6))

    if labels is None:
        plt.scatter(X[:, 0], X[:, 1], color="gray", s=15)
    else:
        # Plot each cluster separately; mark DBSCAN noise with crosses.
        for cluster in np.unique(labels):
            points = X[labels == cluster]
            if cluster == -1:
                plt.scatter(points[:, 0], points[:, 1], color="black",
                            marker="x", s=30, label="Noise")
            else:
                plt.scatter(points[:, 0], points[:, 1], s=15,
                            color=plt.get_cmap("tab10")(int(cluster) % 10),
                            label=f"Cluster {cluster}")

    # Centroids are provided only for K-means results.
    if centroids is not None:
        plt.scatter(centroids[:, 0], centroids[:, 1], color="black",
                    marker="X", s=120, label="Centroids")

    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.axis("equal")
    plt.grid(alpha=0.3)
    if labels is not None or centroids is not None:
        plt.legend()
    plt.tight_layout()


def plot_3d(X, title, labels=None, centroids=None):
    """Plot 3D input data, reference labels or clustering results."""
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    if labels is None:
        ax.scatter(X[:, 0], X[:, 1], X[:, 2], color="gray", s=15)
    else:
        for cluster in np.unique(labels):
            points = X[labels == cluster]
            if cluster == -1:
                ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                           color="black", marker="x", s=30, label="Noise")
            else:
                ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                           s=15, color=plt.get_cmap("tab10")(int(cluster) % 10),
                           label=f"Cluster {cluster}")

    if centroids is not None:
        ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2],
                   color="black", marker="X", s=120, label="Centroids")

    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_zlabel("Feature 3")
    # Preserve the proportions and use the same viewing angle in all 3D plots.
    ax.set_box_aspect(np.ptp(X, axis=0))
    ax.view_init(elev=25, azim=45)
    if labels is not None or centroids is not None:
        ax.legend()
    plt.tight_layout()


# ==================================================
# 3. Input data and reference clusters
# ==================================================

# Gray plots show the input data without reference labels.
plot_2d(X_A, "Dataset A - Input data")
plot_2d(X_B, "Dataset B - Input data")
plot_2d(X_C_2D, "Dataset C - Input data (2D)")
plot_3d(X_C, "Dataset C - Input data (3D)")

# Reference labels are used only for visualization and validation.
plot_2d(X_A, "Dataset A - Reference clusters", y_A)
plot_2d(X_B, "Dataset B - Reference clusters", y_B)
plot_2d(X_C_2D, "Dataset C - Reference clusters (2D)", y_C)
plot_3d(X_C, "Dataset C - Reference clusters (3D)", y_C)


# ==================================================
# 4. K-means clustering
# ==================================================

def run_kmeans(X, k, name):
    """Fit K-means and return the model, predicted labels and centroids."""
    # Retain the solution with the lowest inertia from ten initializations.
    model = KMeans(n_clusters=k, init="k-means++", n_init=10,
                   max_iter=300, random_state=42)
    labels = model.fit_predict(X)
    centroids = model.cluster_centers_

    print(f"\nDataset {name} - K-means (k={k})")
    print("Cluster centers:", centroids)
    print("Inertia:", round(model.inertia_, 2))
    print("Number of iterations:", model.n_iter_)
    return model, labels, centroids


# Use the known number of generated clusters, including both versions of C.
kmeans_A, labels_A, centroids_A = run_kmeans(X_A, 3, "A")
kmeans_B, labels_B, centroids_B = run_kmeans(X_B, 2, "B")
kmeans_C_2D, labels_C_2D, centroids_C_2D = run_kmeans(X_C_2D, 3, "C (2D)")
kmeans_C, labels_C, centroids_C = run_kmeans(X_C, 3, "C (3D)")

plot_2d(X_A, "Dataset A - K-means (k=3)", labels_A, centroids_A)
plot_2d(X_B, "Dataset B - K-means (k=2)", labels_B, centroids_B)
plot_2d(X_C_2D, "Dataset C - K-means (2D, k=3)", labels_C_2D, centroids_C_2D)
plot_3d(X_C, "Dataset C - K-means (3D, k=3)", labels_C, centroids_C)


# ==================================================
# 5. Effect of K-means initialization
# ==================================================

# Test both methods in the full feature space of each dataset.
datasets = [("A", X_A, y_A, 3), ("B", X_B, y_B, 2),
            ("C (3D)", X_C, y_C, 3)]

for name, X, y_true, k in datasets:
    print(f"\nDataset {name} - Initialization experiment")

    for method in ["random", "k-means++"]:
        inertia_values = []
        iteration_values = []
        ari_values = []
        worst_inertia = -1

        # Run ten independent trials with one initialization per trial.
        for seed in range(10):
            model = KMeans(n_clusters=k, init=method, n_init=1,
                           max_iter=300, random_state=seed)
            labels = model.fit_predict(X)
            inertia_values.append(model.inertia_)
            iteration_values.append(model.n_iter_)
            ari_values.append(adjusted_rand_score(y_true, labels))

            # Retain the worst solution according to the objective function.
            if model.inertia_ > worst_inertia:
                worst_inertia = model.inertia_
                worst_labels = labels.copy()
                worst_centroids = model.cluster_centers_.copy()
                worst_seed = seed

        print("\nInitialization:", method)
        print("Mean inertia:", round(np.mean(inertia_values), 2))
        print("Minimum inertia:", round(np.min(inertia_values), 2))
        print("Maximum inertia:", round(np.max(inertia_values), 2))
        print("Standard deviation of inertia:", round(np.std(inertia_values), 2))
        print("Mean number of iterations:", round(np.mean(iteration_values), 2))
        print("Mean ARI:", round(np.mean(ari_values), 4))

        # Illustrate the effect of an unfavorable random initialization.
        if name == "A" and method == "random":
            plot_2d(X, f"Dataset A - Random initialization (seed={worst_seed})",
                    worst_labels, worst_centroids)


# ==================================================
# 6. Effect of the number of K-means clusters
# ==================================================

# Change k on Dataset A while keeping the other parameters constant.
for k in [2, 3, 4]:
    if k == 3:
        model, labels, centroids = kmeans_A, labels_A, centroids_A
    else:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10,
                       max_iter=300, random_state=42)
        labels = model.fit_predict(X_A)
        centroids = model.cluster_centers_

    print(f"\nDataset A - Number of clusters: {k}")
    print("Inertia:", round(model.inertia_, 2))
    print("Number of iterations:", model.n_iter_)
    print("ARI:", round(adjusted_rand_score(y_A, labels), 4))

    # The baseline plot for k=3 already exists.
    if k != 3:
        plot_2d(X_A, f"Dataset A - K-means (k={k})", labels, centroids)


# ==================================================
# 7. DBSCAN clustering
# ==================================================

def run_dbscan(X, eps, min_samples, name):
    """Fit DBSCAN and return the predicted cluster labels."""
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)

    # Label -1 represents noise and is excluded from the cluster count.
    n_clusters = np.sum(np.unique(labels) != -1)
    n_noise = np.sum(labels == -1)
    print(f"\nDataset {name} - DBSCAN")
    print("Eps:", eps)
    print("Min samples:", min_samples)
    print("Number of clusters:", n_clusters)
    print("Number of noise points:", n_noise)
    print("Noise percentage:", round(n_noise / len(labels) * 100, 2))
    return labels


# Use a smaller radius for B because of its smaller feature scale.
# Both versions of C use the same parameters for a controlled comparison.
dbscan_labels_A = run_dbscan(X_A, 0.6, 5, "A")
dbscan_labels_B = run_dbscan(X_B, 0.15, 5, "B")
dbscan_labels_C_2D = run_dbscan(X_C_2D, 0.9, 5, "C (2D)")
dbscan_labels_C = run_dbscan(X_C, 0.9, 5, "C (3D)")

plot_2d(X_A, "Dataset A - DBSCAN (eps=0.6)", dbscan_labels_A)
plot_2d(X_B, "Dataset B - DBSCAN (eps=0.15)", dbscan_labels_B)
plot_2d(X_C_2D, "Dataset C - DBSCAN (2D, eps=0.9)", dbscan_labels_C_2D)
plot_3d(X_C, "Dataset C - DBSCAN (3D, eps=0.9)", dbscan_labels_C)


# ==================================================
# 8. Validation and comparison of algorithms
# ==================================================

# ARI compares partitions independently of the numerical cluster labels.
# Keep all points, including those classified by DBSCAN as noise.
results = [
    ("A", y_A, labels_A, dbscan_labels_A),
    ("B", y_B, labels_B, dbscan_labels_B),
    ("C (2D)", y_C, labels_C_2D, dbscan_labels_C_2D),
    ("C (3D)", y_C, labels_C, dbscan_labels_C)
]

print("\nValidation - Adjusted Rand Index (ARI)")
for name, y_true, kmeans_labels, dbscan_labels in results:
    print(f"\nDataset {name}")
    print("K-means ARI:", round(adjusted_rand_score(y_true, kmeans_labels), 4))
    print("DBSCAN ARI:", round(adjusted_rand_score(y_true, dbscan_labels), 4))

# ==================================================
# 9. Verification of DBSCAN eps (k-distance graph)
# ==================================================

# For each point, compute the distance to its min_samples-th nearest
# neighbor (the point itself included, as in DBSCAN). A point is a core
# point if this distance is <= eps. The sorted distances form the
# k-distance graph (Ester et al. 1996); eps should lie near its knee.
eps_check = [("A", X_A, 0.6), ("B", X_B, 0.15),
             ("C (2D)", X_C_2D, 0.9), ("C (3D)", X_C, 0.9)]
min_samples = 5

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
print("\nVerification of eps - distance to the 5th nearest neighbor")
for ax, (name, X, eps) in zip(axes.ravel(), eps_check):
    distances, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    k_dist = np.sort(distances[:, -1])
    core_share = np.mean(k_dist <= eps) * 100

    print(f"\nDataset {name}")
    print("Median:", round(np.median(k_dist), 3))
    print("95th percentile:", round(np.percentile(k_dist, 95), 3))
    print("Maximum:", round(k_dist.max(), 3))
    print("Eps:", eps)
    print("Core points (%):", round(core_share, 2))

    ax.plot(np.arange(1, len(k_dist) + 1), k_dist, color="tab:blue")
    ax.axhline(eps, color="red", linestyle="--", label=f"eps = {eps}")
    ax.set_title(f"Dataset {name}")
    ax.set_xlabel("Points sorted by distance")
    ax.set_ylabel("Distance to 5th nearest neighbor")
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("k-distance graph (min_samples = 5)")
plt.tight_layout()


# ==================================================
# 10. Sensitivity of DBSCAN to eps
# ==================================================

# Run DBSCAN with several eps values while keeping min_samples = 5.
# The values used in section 7 are included for comparison.
eps_grid = [("A", X_A, y_A, [0.3, 0.45, 0.6, 1.0, 1.5]),
            ("B", X_B, y_B, [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]),
            ("C (3D)", X_C, y_C, [0.5, 0.7, 0.9, 1.2, 2.0])]

print("\nSensitivity of DBSCAN to eps (min_samples = 5)")
for name, X, y_true, eps_values in eps_grid:
    print(f"\nDataset {name}")
    for eps in eps_values:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        n_clusters = np.sum(np.unique(labels) != -1)
        n_noise = np.sum(labels == -1)
        print(f"Eps: {eps}  Clusters: {n_clusters}  Noise points: {n_noise}  "
              f"ARI: {round(adjusted_rand_score(y_true, labels), 4)}")


# Display all figures only after all computations are complete.
plt.show()
