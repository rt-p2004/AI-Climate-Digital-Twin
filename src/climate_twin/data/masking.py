import numpy as np
import rioxarray
import xarray as xr


class SpatialMasker:

    @staticmethod
    def _ordered_slice(coord, lo, hi):
        if coord.values[0] < coord.values[-1]:
            return slice(lo, hi)
        return slice(hi, lo)

    def clip(self, dataset: xr.Dataset, boundary, buffer_deg: float = 0.0):

        boundary = boundary.to_crs("EPSG:4326")

        # Expand bbox crop by buffer so no candidate edge cells are lost
        minx, miny, maxx, maxy = boundary.total_bounds

        dataset = dataset.sel(
            lon=self._ordered_slice(dataset.lon, minx - buffer_deg, maxx + buffer_deg),
            lat=self._ordered_slice(dataset.lat, miny - buffer_deg, maxy + buffer_deg),
        )

        print(
            f"lat dir: {dataset.lat.values[0]:.2f} -> {dataset.lat.values[-1]:.2f} | "
            f"after crop: lat={dataset.sizes['lat']}, lon={dataset.sizes['lon']}"
        )

        # rio needs spatial dims declared and a CRS
        dataset = dataset.rio.set_spatial_dims(x_dim="lon", y_dim="lat")
        dataset = dataset.rio.write_crs("EPSG:4326")

        clipped = dataset.rio.clip(
            boundary.geometry,
            boundary.crs,
            all_touched=True,   # keep any cell that overlaps UP at all
            drop=True,
        )

        var = list(clipped.data_vars)[0]
        n_valid = int(np.isfinite(clipped[var].isel(time=0)).sum().values)
        print("Mask valid:", n_valid)

        return clipped