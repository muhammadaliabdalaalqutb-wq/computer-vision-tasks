import numpy as np
import matplotlib.pyplot as plt


def generate_data(points_per_cluster=100, seed=42):
    np.random.seed(seed)
    c1 = np.random.randn(points_per_cluster, 2) + np.array([2, 2])
    c2 = np.random.randn(points_per_cluster, 2) + np.array([8, 3])
    c3 = np.random.randn(points_per_cluster, 2) + np.array([5, 9])
    return np.vstack((c1, c2, c3))


def kmeans(data, k=3, max_iters=100):
    random_idx = np.random.choice(len(data), k, replace=False)
    centroids = data[random_idx]

    for _ in range(max_iters):
        distances = np.linalg.norm(data[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)

        new_centroids = np.array([
            data[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i]
            for i in range(k)
        ])

        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids

    return labels, centroids


def plot_results(data, labels, centroids, save_path="kmeans_result.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(data[:, 0], data[:, 1], c="gray", alpha=0.7)
    axes[0].set_title("Before K-Means")
    axes[0].set_xlabel("X")
    axes[0].set_ylabel("Y")

    axes[1].scatter(data[:, 0], data[:, 1], c=labels, cmap="viridis", alpha=0.7)
    axes[1].scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=200, label="Centroids")
    axes[1].set_title("After K-Means (K=3)")
    axes[1].set_xlabel("X")
    axes[1].set_ylabel("Y")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


if __name__ == "__main__":
    points = generate_data()
    labels, centroids = kmeans(points, k=3)
    plot_results(points, labels, centroids)