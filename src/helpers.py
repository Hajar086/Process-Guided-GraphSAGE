import numpy as np
import pandas as pd
import xarray as xr


def reach_key(value):

    if isinstance(value, bytes):
        value = value.decode()

    if isinstance(value, (int, np.integer)):
        return str(int(value))

    if isinstance(value, (float, np.floating)):
        if np.isfinite(value) and value.is_integer():
            return str(int(value))

    value = str(value).strip()

    if value.endswith(".0") and value[:-2].isdigit():
        return value[:-2]

    return value


def canonical(ds, target):

    dims = ds[target].dims

    if len(dims) != 2:
        raise ValueError(f"Unexpected dimensions: {dims}")

    date_dims = [
        d for d in dims
        if np.issubdtype(ds[d].dtype, np.datetime64)
    ]

    if len(date_dims) != 1:
        raise ValueError("Cannot identify date coordinate")

    td = date_dims[0]
    rd = next(d for d in dims if d != td)

    ds = ds.rename({
        old: new
        for old, new in [(td, "date"), (rd, "reach")]
        if old != new
    })

    ds = ds.assign_coords(
        reach=[reach_key(x) for x in ds.reach.values]
    )

    assert pd.Index(ds.reach.values).is_unique
    assert pd.Index(ds.date.values).is_unique

    return ds.sortby("date")


def load_datasets(config):

    obs = canonical(
        xr.open_zarr(
            config["obs"],
            chunks=None,
            consolidated=None
        ),
        "temp_c"
    )

    phys = canonical(
        xr.open_zarr(
            config["phys"],
            chunks=None,
            consolidated=None
        ),
        "seg_tave_water"
    )

    obs = obs.reindex(reach=phys.reach.values)

    return obs, phys
