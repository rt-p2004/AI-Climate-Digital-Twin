import numpy as np
import xarray as xr


class ClimateAligner:
    """
    Align climate datasets to a common lat/lon grid (and optionally a common time axis).

    Temperature-like fields use bilinear interpolation (smooth spatial field).
    Rainfall-like fields use nearest neighbour to avoid smearing discrete events
    and to prevent negative values from interpolation overshoot.
    """

    def __init__(self, snap_coords: bool = True, atol: float = 1e-6):
        # snap_coords: after interp, force lat/lon to *exactly* match the reference
        # so downstream xr.merge doesn't trip on 1e-12 float differences.
        self.snap_coords = snap_coords
        self.atol = atol

    # ------------------------------------------------------------------ #
    # Core spatial alignment
    # ------------------------------------------------------------------ #

    def align_to_reference(
        self,
        source: xr.Dataset,
        reference: xr.Dataset,
        method: str = "linear",
    ) -> xr.Dataset:
        """
        Regrid `source` onto `reference`'s lat/lon grid.

        method: "linear" for smooth fields (temperature), "nearest" for
        discontinuous fields (rainfall).
        """

        if method not in {"linear", "nearest"}:
            raise ValueError(f"method must be 'linear' or 'nearest', got {method!r}")

        aligned = source.interp(
            lat=reference.lat,
            lon=reference.lon,
            method=method,
        )

        if self.snap_coords:
            aligned = aligned.assign_coords(
                lat=reference.lat,
                lon=reference.lon,
            )

        return aligned

    # ------------------------------------------------------------------ #
    # Convenience: align many sources at once, pick method per variable
    # ------------------------------------------------------------------ #

    def align_many(
        self,
        sources: dict[str, xr.Dataset],
        reference: xr.Dataset,
        methods: dict[str, str] | None = None,
        default_method: str = "linear",
    ) -> dict[str, xr.Dataset]:
        """
        sources : {name: dataset}
        methods : {name: "linear" | "nearest"}  — optional per-source override
        """
        methods = methods or {}
        return {
            name: self.align_to_reference(
                source=ds,
                reference=reference,
                method=methods.get(name, default_method),
            )
            for name, ds in sources.items()
        }

    # ------------------------------------------------------------------ #
    # Time alignment (intersection of dates)
    # ------------------------------------------------------------------ #

    @staticmethod
    def align_time(*datasets: xr.Dataset) -> tuple[xr.Dataset, ...]:
        """
        Restrict all datasets to the intersection of their time coordinates.
        Prevents all-NaN rows after xr.merge when sources cover different ranges.
        """
        aligned = xr.align(*datasets, join="inner")
        return aligned

    # ------------------------------------------------------------------ #
    # Verification
    # ------------------------------------------------------------------ #

    def verify(self, *datasets: xr.Dataset) -> None:
        """
        Raise if datasets don't share the same lat/lon (within atol) and time.
        Call after aligning to catch silent mismatches before merging.
        """
        ref = datasets[0]
        for i, ds in enumerate(datasets[1:], start=1):
            if not np.allclose(ds.lat.values, ref.lat.values, atol=self.atol):
                raise ValueError(f"lat mismatch between dataset 0 and {i}")
            if not np.allclose(ds.lon.values, ref.lon.values, atol=self.atol):
                raise ValueError(f"lon mismatch between dataset 0 and {i}")
            if "time" in ds.dims and "time" in ref.dims:
                if not np.array_equal(ds.time.values, ref.time.values):
                    raise ValueError(f"time mismatch between dataset 0 and {i}")