import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
import xarray as xr


def embeddings_to_rgb_xarray(
    embeddings: np.ndarray,
    cube_patch: xr.Dataset,
    dimensions: tuple[int, int] = None,
    random_state: int = 42,
) -> xr.DataArray:
  emb = np.asarray(embeddings, dtype=np.float32)
  if emb.ndim != 2:
    raise ValueError(
        f"Esperado embeddings 2D (n_pixels, n_dims), recebido {emb.shape}."
    )

  n_pixels, n_dims = emb.shape
  n_comp = min(3, n_dims)

  pca = PCA(n_components=n_comp, random_state=random_state)
  rgb = pca.fit_transform(emb)

  if n_comp < 3:
    rgb = np.pad(rgb, ((0, 0), (0, 3 - n_comp)), mode="constant")

  rgb_norm = MinMaxScaler().fit_transform(rgb)
  rgb_norm = np.clip(rgb_norm, 0.0, 1.0)

  ny = int(cube_patch.sizes.get("y", 0))
  nx = int(cube_patch.sizes.get("x", 0))

  if dimensions is not None:
    d0, d1 = dimensions
    assert (
        d0 * d1 == n_pixels
    ), f"Incompatible dimensions: {d0}*{d1} != {n_pixels}"
  else:
    assert (
        ny * nx == n_pixels
    ), f"Incompatible shape: {ny}*{nx} != {n_pixels}"

  # cube_to_samples usa stack(pixel=("x", "y")), então o array achatado está em ordem (x, y)
  rgb_xy = rgb_norm.reshape(nx, ny, 3)

  # Converte de (x, y, 3) para (3, y, x) preservando a orientação espacial
  rgb_cube = rgb_xy.transpose(2, 1, 0)

  da_rgb = xr.DataArray(
      rgb_cube,
      dims=("band", "y", "x"),
      coords={
          "band": ["red", "green", "blue"],
          "y": (
              cube_patch.coords["y"].values[:ny]
              if "y" in cube_patch.coords
              else np.arange(ny)
          ),
          "x": (
              cube_patch.coords["x"].values[:nx]
              if "x" in cube_patch.coords
              else np.arange(nx)
          ),
      },
      name="pca_rgb",
  )

  print(
      "Variância explicada (R=PC1, G=PC2, B=PC3):",
      np.round(pca.explained_variance_ratio_, 4),
  )
  return da_rgb
