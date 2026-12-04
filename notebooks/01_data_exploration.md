# Data Exploration Notes (do this before running data_preprocessing.py)

## 1. Download CMIP6 data

Go to https://esgf-node.llnl.gov/search/cmip6/ and filter by:
- **Experiment:** `historical` (real-world-like run, easiest to reason about) or `ssp245`
- **Variable:** `tas` (near-surface air temperature) and `pr` (precipitation)
- **Frequency:** `mon` (monthly) — much smaller files than daily, good for a first version
- **Source (model):** pick ONE, e.g. `MIROC6`, `CanESM5`, or `NorESM2-LM` — smaller
  grid resolution models download and train faster
- **Variant label:** any single `r1i1p1f1`-style run is fine for a first pass

Download the `.nc` files into `data/raw/`.

## 2. Sanity-check a file before running the full pipeline

```python
import xarray as xr
ds = xr.open_dataset("data/raw/your_file.nc")
print(ds)
print(ds["tas"].shape)   # should be (time, lat, lon)
ds["tas"].isel(time=0).plot()
```

Things to check:
- [ ] Variable names match what's in `configs/config.yaml` (`tas`, `pr`)
- [ ] No huge chunks of NaN (missing data) — if there are, note the % missing
- [ ] Units make sense (`tas` is usually in Kelvin, `pr` in kg m-2 s-1) — you may
      want to convert `tas` to Celsius for a more interpretable report, though
      it doesn't matter for the GAN itself since we normalize to [-1, 1] anyway
- [ ] Time range and number of time steps (this becomes your sample count N)

## 3. Decide on grid size

CMIP6 native resolution varies by model (anywhere from ~1° to ~2.5°). The
`spatial_size` in `config.yaml` is what everything gets regridded to before
training — start with `[64, 64]` for fast iteration, increase later if your
report needs higher-resolution generated maps.

## 4. Report-writing tip

Screenshot a raw `tas`/`pr` map from this exploration step for your report's
"Data" section — it's a quick, real result to show early even before the GAN
is trained.
