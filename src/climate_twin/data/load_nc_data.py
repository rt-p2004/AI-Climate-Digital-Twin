from pathlib import Path

import numpy as np
import xarray as xr

from climate_twin.data.shape_loader import ShapeLoader
from climate_twin.data.masking import SpatialMasker
from climate_twin.data.dataset_writer import DatasetWriter
from climate_twin.data.grd_reader import IMDGRDReader
from climate_twin.data.rainfall_loader import RainfallLoader
from climate_twin.data.temperature_loader import TemperatureLoader


# ----------------------------------------------------
# Paths
# ----------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "raw"

RAINFALL_DIR = DATA_DIR / "Rainfall"      # .nc files
TMAX_DIR = DATA_DIR / "max_temp"          # .grd files
TMIN_DIR = DATA_DIR / "min_temp"          # .grd files

BOUNDARY_FILE = (
    DATA_DIR / "shapefiles" / "UP_Boundary" / "UP_Boundary.shp"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "interim"

RAINFALL_BUFFER = 0.0     # 0.25° grid
TEMP_BUFFER = 0.5         # 1° grid, buffer by half a cell


# ----------------------------------------------------
# Coord standardization for .nc rainfall files
# ----------------------------------------------------

_COORD_ALIASES = {
    "TIME": "time", "time": "time",
    "LATITUDE": "lat", "latitude": "lat", "LAT": "lat",
    "LONGITUDE": "lon", "longitude": "lon", "LON": "lon",
}


def standardize_dataset(ds, variable):
    coord_map = {
        src: dst
        for src, dst in _COORD_ALIASES.items()
        if src in ds.coords and src != dst
    }
    if coord_map:
        ds = ds.rename(coord_map)

    candidates = [
        name for name, da in ds.data_vars.items()
        if {"time", "lat", "lon"}.issubset(set(da.dims))
    ]
    if not candidates:
        candidates = list(ds.data_vars)

    source_var = candidates[0]
    if source_var != variable:
        ds = ds.rename({source_var: variable})

    return ds


# ----------------------------------------------------
# Grid consistency check across years
# ----------------------------------------------------

def _check_grid(datasets, tol=1e-6):
    ref = datasets[0]
    for ds in datasets[1:]:
        same = (
            ds.lat.shape == ref.lat.shape
            and ds.lon.shape == ref.lon.shape
            and np.allclose(ds.lat.values, ref.lat.values, atol=tol)
            and np.allclose(ds.lon.values, ref.lon.values, atol=tol)
        )
        if not same:
            raise ValueError(
                "Grid drift detected — lat/lon coords do not match "
                "across input files."
            )


# ----------------------------------------------------
# Post-clip pipeline (missing values + concat + interp)
# ----------------------------------------------------

def _finalize(datasets, variable):
    _check_grid(datasets)

    combined = xr.concat(
        datasets, dim="time", combine_attrs="override"
    ).sortby("time")

    combined[variable] = combined[variable].interpolate_na(
        dim="time",
        method="linear",
        fill_value="extrapolate",
    )

    n_nan = int(combined[variable].isnull().sum())
    print(
        f"{variable}: final shape {combined[variable].shape}, "
        f"remaining NaN = {n_nan}"
    )
    return combined


# ----------------------------------------------------
# Rainfall: read from .nc
# ----------------------------------------------------

def load_rainfall_nc(folder, loader, masker, boundary, buffer_deg):
    files = sorted(folder.glob("*.nc"))
    if not files:
        raise FileNotFoundError(f"No .nc files found in {folder}")

    print(f"\nLoading {len(files)} rainfall .nc files")

    datasets = []
    for file in files:
        print(f"Loading {file.name}")

        with xr.open_dataset(file) as ds:
            ds = standardize_dataset(ds, "rainfall").load()

        ds["rainfall"] = loader.handle_missing(ds["rainfall"])
        ds = masker.clip(ds, boundary, buffer_deg=buffer_deg)
        datasets.append(ds)

    return _finalize(datasets, "rainfall")


# ----------------------------------------------------
# Temperature: read from .grd
# ----------------------------------------------------

def load_temperature_grd(folder, variable, reader, loader, masker, boundary,
                         buffer_deg):
    files = sorted(folder.glob("*.grd")) + sorted(folder.glob("*.GRD"))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No .grd files found in {folder}")

    print(f"\nLoading {len(files)} {variable} .grd files")

    datasets = []
    for file in files:
        print(f"Loading {file.name}")

        ds = reader.read(file)
        ds[variable] = loader.handle_missing(ds[variable])
        ds = masker.clip(ds, boundary, buffer_deg=buffer_deg)
        datasets.append(ds)

    return _finalize(datasets, variable)


# ----------------------------------------------------
# Main loader
# ----------------------------------------------------

def load_imd_data():
    print(f"PROJECT_ROOT = {PROJECT_ROOT}")

    boundary = ShapeLoader().load(BOUNDARY_FILE)
    masker = SpatialMasker()

    rainfall = load_rainfall_nc(
        RAINFALL_DIR,
        loader=RainfallLoader(),
        masker=masker, boundary=boundary,
        buffer_deg=RAINFALL_BUFFER,
    )

    tmax = load_temperature_grd(
        TMAX_DIR, "tmax",
        reader=IMDGRDReader("temp_1deg", "tmax"),
        loader=TemperatureLoader("tmax"),
        masker=masker, boundary=boundary,
        buffer_deg=TEMP_BUFFER,
    )

    tmin = load_temperature_grd(
        TMIN_DIR, "tmin",
        reader=IMDGRDReader("temp_1deg", "tmin"),
        loader=TemperatureLoader("tmin"),
        masker=masker, boundary=boundary,
        buffer_deg=TEMP_BUFFER,
    )

    return rainfall, tmax, tmin


# ----------------------------------------------------
# Script
# ----------------------------------------------------

if __name__ == "__main__":
    rainfall, tmax, tmin = load_imd_data()

    writer = DatasetWriter()
    writer.save(rainfall, OUTPUT_DIR / "rainfall_up.nc")
    writer.save(tmax, OUTPUT_DIR / "tmax_up.nc")
    writer.save(tmin, OUTPUT_DIR / "tmin_up.nc")

    print("\nPreprocessing completed successfully.")