import xarray as xr

from climate_twin.preprocessing.features import FeatureEngineer

# Load pre-aligned + merged dataset
ds = xr.open_dataset("data/processed/climate_up.nc")

# Engineer features
engineer = FeatureEngineer()
ds = engineer.build(ds)

# Save
ds.to_netcdf("data/processed/climate_features.nc")

print("Saved data/processed/climate_features.nc")