import calendar
import re
from pathlib import Path

import numpy as np
import xarray as xr


class IMDGRDReader:
    """
    Read raw IMD .grd binary files into xarray Datasets.

    IMD publishes each year as a flat binary file: a sequence of
    daily 2D float32 grids, no header, no metadata. The grid spec
    (extent, resolution, fill value, byte order) must be known
    upfront and is validated against the file size at read time.
    """

    SPECS = {
        "rainfall_0p25": dict(
            n_lat=129, n_lon=135,
            lat_start=6.5,  lat_step=0.25,
            lon_start=66.5, lon_step=0.25,
            dtype="<f4",   # little-endian float32
        ),
        "temp_1deg": dict(
            n_lat=31, n_lon=31,
            lat_start=7.5,  lat_step=1.0,
            lon_start=67.5, lon_step=1.0,
            dtype="<f4",
        ),
    }

    def __init__(self, spec_name, variable):
        if spec_name not in self.SPECS:
            raise ValueError(
                f"Unknown spec '{spec_name}'. "
                f"Available: {list(self.SPECS)}"
            )
        self.spec = self.SPECS[spec_name]
        self.variable = variable

    @staticmethod
    def _year_from_name(filepath):
        m = re.search(r"(19|20)\d{2}", filepath.stem)
        if not m:
            raise ValueError(
                f"Cannot parse a 4-digit year from '{filepath.name}'"
            )
        return int(m.group(0))

    def read(self, filepath):
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(filepath)

        year = self._year_from_name(filepath)
        n_days = 366 if calendar.isleap(year) else 365
        n_lat = self.spec["n_lat"]
        n_lon = self.spec["n_lon"]

        expected = n_days * n_lat * n_lon * 4
        actual = filepath.stat().st_size

        if actual != expected:
            raise ValueError(
                f"{filepath.name}: size {actual} B does not match "
                f"expected {expected} B "
                f"({n_days} days x {n_lat} lat x {n_lon} lon x 4). "
                "Check the grid spec, byte order, or file integrity."
            )

        arr = np.fromfile(filepath, dtype=self.spec["dtype"])
        arr = arr.reshape(n_days, n_lat, n_lon).astype(np.float32)

        lat = self.spec["lat_start"] + np.arange(n_lat) * self.spec["lat_step"]
        lon = self.spec["lon_start"] + np.arange(n_lon) * self.spec["lon_step"]
        time = np.array(
            [np.datetime64(f"{year:04d}-01-01") + np.timedelta64(d, "D")
             for d in range(n_days)]
        )

        return xr.Dataset(
            data_vars={self.variable: (("time", "lat", "lon"), arr)},
            coords=dict(time=time, lat=lat.astype(np.float32),
                        lon=lon.astype(np.float32)),
        )