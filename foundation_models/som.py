import numpy as np

def plot_embedding(embedding):
    bands = list(embedding.keys())
    values = embedding.values
    norm = mcolors.Normalize(vmin=values.min(), vmax=values.max())
    cmap = matplotlib.colormaps["RdYlGn"]
    fig, ax = plt.subplots(figsize=(12,5))
    ax.plot(bands, values, color="gray", alpha=0.4)
    sc = ax.scatter(
        bands, values,
        c=values,
        cmap=cmap,
        norm=norm,
        s=80,
        edgecolors="black"
    )
    fig.colorbar(sc, ax=ax, label="Value")
    ax.set_xlabel("Bands")
    ax.set_ylabel("Value")
    ax.set_title("Band Values (Red = Low, Green = High)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def plot_som_distances_embedding(embedding, values = False):
    embedding = embedding.values
    Z = embedding.reshape(8, 8)
    X, Y = np.meshgrid(np.arange(8), np.arange(8))
    
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(
        X, Y, Z,
        cmap='viridis',
        edgecolor='k',
        linewidth=0.5
    )
    if values:
        for i in range(8):
            for j in range(8):
                ax.text(j, i, Z[i, j], f"{Z[i,j]:.3f}", fontsize=7)
    ax.set_xlabel("SOM Column")
    ax.set_ylabel("SOM Row")
    ax.set_zlabel("Distance")
    ax.set_title("3D Map of SOM Distances Embedding")
    fig.colorbar(surf, shrink=0.6, label="Distance")
    plt.tight_layout()
    plt.show()

class SOMFoundationModel:
    def __init__(self, grid_dimensions, input_dimension, metric="euclidean"):
        self.rows, self.cols = grid_dimensions
        self.num_neurons = self.rows * self.cols
        self.input_dim = input_dimension
        self.metric = metric
        weights = np.random.randn(self.num_neurons, input_dimension)
        weights /= np.linalg.norm(weights, axis=1, keepdims=True) + 1e-12
        self.weights = weights
        gy, gx = np.meshgrid(
            np.arange(self.rows),
            np.arange(self.cols),
            indexing="ij"
        )
        self.grid_coords = np.column_stack((gy.ravel(), gx.ravel()))

    def _prepare_input(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        elif X.ndim == 2:
            # Série temporal (46,9)
            if X.shape[1] != self.input_dim:
                X = X.reshape(1, -1)
        if X.shape[1] != self.input_dim:
            raise ValueError(f"Esperado {self.input_dim} atributos, recebido {X.shape[1]}")
        return X

    def _compute_distances(self, X):
        X = self._prepare_input(X)
        if self.metric == "euclidean":
            x_sq = np.sum(X**2, axis=1, keepdims=True)
            w_sq = np.sum(self.weights**2, axis=1)[None, :]
            dot = X @ self.weights.T
            return np.sqrt(np.maximum(x_sq + w_sq - 2 * dot, 0))
        return -(X @ self.weights.T)

    def best_matching_units(self, X):
        d = self._compute_distances(X)
        return np.argmin(d, axis=1)

    def organize_batch(self, X, eta, sigma):
        X = self._prepare_input(X)
        bmus = self.best_matching_units(X)

        for sample, bmu in zip(X, bmus):
            center = self.grid_coords[bmu]
            dist2 = np.sum((self.grid_coords - center) ** 2, axis=1)
            h = np.exp(-dist2 / (2 * sigma**2))
            self.weights += (eta * h[:, None] * (sample - self.weights))

    def embedding_by_bmu(self, X):
        """
        One-hot do BMU.
        """
        bmu = self.best_matching_units(X)[0]
        emb = np.zeros(self.num_neurons, dtype=float)
        emb[bmu] = 1.0
        return emb
    
    def embedding_by_distance_profile(self, X):
        """
        Perfil de ativação baseado na distância aos neurônios.
        """
        d = self._compute_distances(X)[0]
        d = d - d.min()
        activation = np.exp(-d / (d.std() + 1e-12))
        return activation / activation.sum()

    def embedding_by_similarity(self, X):
        """
        Similaridade cosseno com todos os neurônios.
        """
        X = self._prepare_input(X)[0]
        x = X / (np.linalg.norm(X) + 1e-12)
        w = self.weights / (np.linalg.norm(self.weights, axis=1, keepdims=True) + 1e-12)
        sim = w @ x
        sim -= sim.min()
        return sim / (sim.sum() + 1e-12)

    def embedding_by_topk(self, X, k=5):
        """
        Histograma esparso usando os k neurônios mais próximos.
        """
        d = self._compute_distances(X)[0]
        idx = np.argsort(d)[:k]
        emb = np.zeros(self.num_neurons)
        emb[idx] = np.exp(-d[idx])
        emb /= emb.sum()
        return emb

    def embedding_by_soft_activation(self, X):
        """
        Baseando em perfil de ativação suave dos neurônios
        """
        # Calcula as distâncias de cada pixel aos 64 neurônios: formato (N, 64)
        distances = self._compute_distances(X)
        # Converte distâncias em perfil de ativação / similaridade (suave)
        # Quanto menor a distância, maior a ativação
        activations = np.exp(-distances / (distances.std(axis=1, keepdims=True) + 1e-12))
        embeddings = activations / activations.sum(axis=1, keepdims=True)
        return embeddings
