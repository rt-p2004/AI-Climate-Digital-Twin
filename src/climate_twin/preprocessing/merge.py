import xarray as xr
from climate_twin.preprocessing.align import ClimateAligner

rainfall = xr.open_dataset("data/interim/rainfall_up.nc")
tmax = xr.open_dataset("data/interim/tmax_up.nc")
tmin = xr.open_dataset("data/interim/tmin_up.nc")

aligner = ClimateAligner()

tmax = aligner.align_to_reference(source=tmax, reference=rainfall, method="linear")
tmin = aligner.align_to_reference(source=tmin, reference=rainfall, method="linear")

rainfall, tmax, tmin = aligner.align_time(rainfall, tmax, tmin)

aligner.verify(rainfall, tmax, tmin)

ds = xr.merge([rainfall, tmax, tmin])
print(ds)
ds.to_netcdf("data/processed/climate_up.nc")