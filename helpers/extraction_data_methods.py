import json

import numpy as np
import pandas as pd
import xarray as xr
from rasterio.enums import Resampling
from scipy.signal import savgol_filter
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


def extract_bands_ts(samples, line, bands_to_select):
    ts_ = pd.DataFrame(json.loads(samples['time_series'][line]))
    bands_ = ["Index"] + bands_to_select
    ts_ = ts_[bands_]
    return ts_

def extract_bands(samples, bands):
    samples_ = samples.copy()
    for row in range(0, len(samples_)):
        samples_.loc[row, 'time_series'] = json.dumps(extract_bands_ts(samples_, row, bands).to_dict(orient="list"))
    return samples_

def get_band_description(band, bands_description):
    selected = {}
    for band_desc in bands_description:
        if band_desc['name'] == band:
            selected = band_desc
            break
    return selected
    
def normalize_ts(samples, line, bands_description):
    ts_ = pd.DataFrame(json.loads(samples['time_series'][line]))
    for column in ts_.columns:
        if column != "Index":
            band_desc = get_band_description(column, bands_description)
            scale = band_desc['scale']
            ts_[column] = ts_[column] * scale
    return ts_

def normalize_(samples, bands_description):
    samples_ = samples.copy()
    for row in range(0, len(samples_)):
        samples_.loc[row, 'time_series'] = json.dumps(normalize_ts(samples_, row, bands_description).to_dict(orient="list"))
    return samples_

def _set_NaN(value, missing_value):
    if value != missing_value:
        return value
    else:
        return None
    
def std_(X_):
    std = X_.std(axis=0)
    std[std == 0] = 1
    return std

def interpolate_ts(samples, line, bands_description):
    ts_ = pd.DataFrame(json.loads(samples['time_series'][line]))
    for column in ts_.columns:
        if column != "Index":
            band_desc = get_band_description(column, bands_description)
            scale = band_desc['scale']
            missing_value = band_desc['nodata'] * scale
            ts_[column] = ts_[column].apply(lambda x: _set_NaN(x, missing_value)).interpolate(
                method = 'linear',
                limit_direction = 'forward',
                order = 2
            )
    return ts_

def interpolate_single_ts(ts_, bands_description):
    for column in ts_.columns:
        if column != "Index":
            band_desc = get_band_description(column, bands_description)
            scale = band_desc['scale']
            missing_value = band_desc['nodata'] * scale
            ts_[column] = ts_[column].apply(lambda x: _set_NaN(x, missing_value)).interpolate(
                method = 'linear',
                limit_direction = 'forward',
                order = 2
            )
    return ts_

def interpolate_(samples, bands_description):
    samples_ = samples.copy()
    for row in range(0, len(samples_)):
        samples_.loc[row, 'time_series'] = json.dumps(interpolate_ts(samples_, row, bands_description).to_dict(orient="list"))
    return samples_

class SGolay:
    def __init__(self, window_size: int, polynomial_order: int, mode: str = "interp"):
        self.mode = mode
        if (window_size % 2) != 0:
            self.window_size = window_size
        else:
            raise Exception("Window size must be odd number!")
        if window_size > polynomial_order:
            self.polynomial_order = polynomial_order
        else:
            raise Exception("Window size must be higher than the polynomial order!")

    def apply(self, samples, line):
        ts_ = pd.DataFrame(json.loads(samples['time_series'][line]))
        return self.apply_ts(ts_)

    def apply_ts(self, ts_):
        for column in ts_.columns:
            if column != "Index":
                ts_[column] = savgol_filter(
                    ts_[column],
                    window_length=self.window_size,
                    polyorder=self.polynomial_order,
                    mode=self.mode
                )
        return ts_

def smooth_(samples, sgolay):
    samples_ = samples.copy()
    for row in range(0, len(samples_)):
        samples_.loc[row, 'time_series'] = json.dumps(sgolay.apply(samples_, row).to_dict(orient="list"))
    return samples_

def getAllClasses(samples):
    cores_classes = {
        "CORTE SELETIVO": "#FF694D",
        "VEGETACAO NATURAL FLORESTAL SECUNDARIA": "#00991A",
        "VEGETACAO NATURAL FLORESTAL PRIMARIA": "#70FF85",
    }
    classes = np.unique(samples["label"])
    return pd.DataFrame(
        {
            "class_name": classes,
            "index": list(range(len(classes))),
            "color": [cores_classes.get(c, "#808080") for c in classes],
        }
    )

def getClass(samples, index=-1, label=''):
    classes = getAllClasses(samples)
    if index >= 0:
        result = classes[index == classes["index"]]
    if len(label):
        result = classes[label == classes["class_name"]]
    result = result.reset_index(drop = True)
    return result

def extract_features(row_or_string):
    # Caso 1: Série temporal do Sentinel-2 (string JSON ou dict)
    if isinstance(row_or_string, (str, dict)):
        ts = (
            json.loads(row_or_string.replace('""', '"'))
            if isinstance(row_or_string, str)
            else row_or_string
        )
        all_features = [
            np.array(ts[k], dtype=float) for k in ts.keys() if k != "Index"
        ]
        return np.concatenate(all_features)

    # Caso 2: Linha de DataFrame/Series (AlphaEarth ou Tessera)
    if isinstance(row_or_string, (pd.Series, dict)):
        cols = list(row_or_string.keys())

        # Detecção AlphaEarth (A00 .. A63/A64)
        ae_cols = sorted(
            [c for c in cols if c.startswith("A") and c[1:].isdigit()]
        )
        if ae_cols:
            return np.array([float(row_or_string[c]) for c in ae_cols])

        # Detecção Tessera (T0 .. T127 ou T00 .. T127)
        tes_cols = sorted(
            [c for c in cols if c.startswith("T") and c[1:].isdigit()],
            key=lambda x: int(x[1:]),
        )
        if tes_cols:
            return np.array([float(row_or_string[c]) for c in tes_cols])

        # Caso seja uma linha que contenha a coluna 'time_series'
        if "time_series" in row_or_string:
            return extract_features(row_or_string["time_series"])

    raise ValueError(
        "Formato não reconhecido para extração de features (esperado JSON de série temporal, AlphaEarth ou Tessera)."
    )

### Método para codificar as labels
def encode_label(samples, label_):
    return int(getClass(samples, label = label_)['index'].iloc[0])

def one_hot(labels, num_classes):
    """Converte uma lista de índices inteiros em uma matriz/vetor one-hot."""
    return np.eye(num_classes)[labels]

def plot_dist(train, val, test):
    # Quantidade de amostras
    train_size = len(train)
    val_size = len(val)
    test_size = len(test)
    
    sizes = [train_size, val_size, test_size]
    labels = [
        f"Train ({train_size})",
        f"Validation ({val_size})",
        f"Test ({test_size})"
    ]
    plt.figure()
    plt.pie(
        sizes,
        labels=labels,
        autopct='%1.1f%%',
        startangle=90
    )
    plt.title("Dataset Split Proportions")
    plt.axis('equal')
    plt.show()

    return train_size, val_size, test_size


def interpolate_and_normalize(data, variables, bands_description):
    # data tem formato (n_vars, n_time)
    out = np.empty_like(data, dtype=np.float64)
    for j, band in enumerate(variables):
        arr = data[j].astype(np.float64, copy=True)
        band_metadata = [
            b for b in bands_description.values()
            if b.get("common_name") == band
        ]
        if band_metadata:
            missing_value = band_metadata[0].get("nodata")
            scale = band_metadata[0].get("scale", 1.0)
            if missing_value is not None:
                arr = np.where(arr == missing_value, np.nan, arr)
            arr = arr * scale
            # Interpolação vetorizada via pandas (bem mais rápida que .apply)
            s = pd.Series(arr).interpolate(
                method="linear",
                limit_direction="forward",
                order=2,
            )
            arr = s.to_numpy()
        out[j] = arr
    return out

def cube_to_samples(
    cube: xr.Dataset,
    bands_description: dict,
    compute: bool = True,
) -> xr.DataArray:
    variables = list(cube.data_vars)
    xarr = cube[variables].to_array(dim="variable")
    if "band" in xarr.dims:
        xarr = xarr.squeeze("band")

    xarr = xarr.transpose("variable", "time", "x", "y")
    if xarr.sizes["x"] == 0 or xarr.sizes["y"] == 0:
        raise ValueError("Grade espacial vazia.")

    # Achata (x, y) em 'pixel' preservando a ordem exata da grade
    sampled_raw = (
        xarr.stack(pixel=("x", "y"))
        .reset_index("pixel")
        .transpose("pixel", "time", "variable")
    )

    result = xr.apply_ufunc(
        interpolate_and_normalize,
        sampled_raw,
        input_core_dims=[["variable", "time"]],
        output_core_dims=[["variable", "time"]],
        kwargs={
            "variables": variables,
            "bands_description": bands_description,
        },
        vectorize=True,
        output_dtypes=[np.float64],
    ).transpose("pixel", "time", "variable")

    return result.compute() if compute else result

def sample_from_cube(
    cube: xr.Dataset,
    bands_description: dict,
    n_samples: int | None = None,
    rate: float | None = None,
    replace: bool = False,
    seed: int | None = 42,
    compute: bool = True,
) -> xr.DataArray:
    if (n_samples is None) == (rate is None):
        raise ValueError("Informe exatamente um parâmetro: 'n_samples' ou 'rate'.")

    variables = list(cube.data_vars)
    xarr = cube[variables].to_array(dim="variable")
    if "band" in xarr.dims:
        xarr = xarr.squeeze("band")
    xarr = xarr.transpose("variable", "time", "x", "y")

    # 1. Sorteia os índices (x, y) ANTES de empilhar/interpolar tudo
    n_x = xarr.sizes["x"]
    n_y = xarr.sizes["y"]
    total = n_x * n_y
    if total == 0:
        raise ValueError("Grade espacial vazia.")

    if n_samples is not None:
        if n_samples <= 0:
            raise ValueError("'n_samples' deve ser maior que zero.")
        k = int(n_samples)
    else:
        if not (0 < rate <= 1):
            raise ValueError("'rate' deve estar no intervalo (0, 1].")
        k = max(1, int(round(total * rate)))

    if not replace and k > total:
        raise ValueError(
            f"Solicitadas {k} amostras sem reposição, mas há apenas {total} pixels."
        )

    rng = np.random.default_rng(seed)
    flat_idx = np.sort(rng.choice(total, size=k, replace=replace))
    x_idx, y_idx = np.unravel_index(flat_idx, (n_x, n_y))

    # Seleciona apenas os k pixels sorteados (usando indexação vetorizada por ponto)
    sampled_raw = xr.DataArray(
        np.stack([
            xarr.isel(x=xr.DataArray(x_idx, dims="pixel"), y=xr.DataArray(y_idx, dims="pixel")).values
            for _ in [0]
        ], axis=0)[0],
        dims=["variable", "time", "pixel"],
        coords={
            "variable": xarr.coords["variable"],
            "time": xarr.coords["time"],
            "x": ("pixel", xarr.coords["x"].values[x_idx]),
            "y": ("pixel", xarr.coords["y"].values[y_idx]),
        },
    ).transpose("pixel", "time", "variable")

    # 2. Aplica a interpolação apenas nos k pixels sorteados
    result = xr.apply_ufunc(
        interpolate_and_normalize,
        sampled_raw,
        input_core_dims=[["variable", "time"]],
        output_core_dims=[["variable", "time"]],
        kwargs={
            "variables": variables,
            "bands_description": bands_description,
        },
        vectorize=True,
        output_dtypes=[np.float64],
    ).transpose("pixel", "time", "variable")

    return result.compute() if compute else result

def generate_train_dataset(samples):
    train_xarr = samples.transpose("pixel", "time", "variable")

    n_pixels = train_xarr.sizes["pixel"]
    n_time = train_xarr.sizes["time"]
    n_vars = train_xarr.sizes["variable"]
    
    # Achata (time, variable) por pixel para padronizar
    X = train_xarr.values.reshape(n_pixels, n_time * n_vars)
    X = StandardScaler().fit_transform(X)

    return X

def rebuid_xarr(X):
    # Reconstrói o DataArray exatamente com as dimensões e coordenadas de train_xarr
    return xr.DataArray(
        X.reshape(n_pixels, n_time, n_vars),
        dims=("pixel", "time", "variable"),
        coords={
            "pixel": train_xarr.coords["pixel"],
            "time": train_xarr.coords["time"],
            "variable": train_xarr.coords["variable"],
        },
    )

def rebuild_img_embeddings(cube, embeddings, N):
    dimensions = (cube.x.shape[0], cube.y.shape[0])
    result = xr.DataArray(
        embeddings.reshape(*dimensions, N),
        dims=("x", "y", "embeddings")
    )

    img = (
        result.assign_coords(
            x=cube.coords["x"].values,
            y=cube.coords["y"].values,
        )
        .rio.write_crs(cube.rio.crs, inplace=False)
        .transpose("embeddings", "y", "x")
    )
    
    img = img.rio.reproject_match(
        cube,
        resampling=Resampling.bilinear,
    )

    return img  
