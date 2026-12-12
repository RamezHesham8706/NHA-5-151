# Sample tiles: real Sentinel-2 imagery from outside EuroSAT

Sixteen 64 x 64 tiles cut from real Sentinel-2 scenes over the Nile Delta, Alexandria and
the Western Desert, so that anyone who opens the app can score a tile without uploading a
file: pick one in **Try a sample** and it is scored on the spot.

Every tile is stored twice, from the same array:

- `sample_XX.npy` — NumPy array, shape `(13, 64, 64)` (CHW), `uint16`
- `sample_XX.tif` — GeoTIFF, 13 bands in the same order, deflate-compressed, band
  descriptions `B01 ... B8A`, EPSG:32635 / EPSG:32636, 10 m pixels

Total size of the folder: **2.7 MB** (limit 20 MB).

## What the numbers are

- **Band order is the training order**: `B01, B02, B03, B04, B05, B06, B07, B08, B09, B10,
  B11, B12, B8A` (see `src/dataset_ms.py`). 20 m and 60 m bands are resampled to the 10 m
  grid of the tile, exactly as the 64 x 64 EuroSAT tiles are.
- **Values are reflectance x 10000, with the +1000 DN radiometric offset removed.**
  Sentinel-2 products from processing baseline 04.00 (25 January 2022) onwards carry a
  +1000 DN offset in every band. The EuroSAT tiles the model was trained on predate it, so
  the offset is subtracted here to put these tiles in the same units. Without that step the
  model sees band values hundreds of standard deviations away from anything it was trained
  on and answers `Industrial` with probability 1.000 for every tile.
- **The app does not guess this.** It reads the processing baseline from the file's own
  product metadata when the file carries one (a GeoTIFF converted from a SAFE granule keeps
  it in its image description); when there is none it leaves the values untouched, says so
  on the page, and lets the uploader declare the tile raw with the **DN offset** control.
  These sixteen samples are already harmonized and are marked as such in `samples.json`.
- **Product level: L1C (top-of-atmosphere).** EuroSAT is built from Sentinel-2 L1C, and the
  scaler shipped with this project (`outputs/pca/phase1/scaler.pkl`) matches TOA
  brightness, not surface reflectance: on L2A the same tiles come out darker and the
  answers degrade. L1C is also the only public product that carries all 13 bands — the
  L2A COG mirrors (Sinergise `sentinel-cogs`, Microsoft Planetary Computer, Digital Earth
  Africa) all omit B10 (cirrus).
- Source scenes: `36RTV` 2026-11-18, `36RUU` 2026-11-18, `36RUV` 2026-09-14 / 09-27 /
  10-24, `36RTU` 2026-09-17, `36RTT` 2026-11-11, `35RQP` 2026-10-12 — Sentinel-2 L1C
  tiles, cloud cover 0-3% over the sampled window.

## The tiles

| File | Centre (lat, lon) | Scene date | Our reading (by eye) | Model says | Size |
| --- | --- | --- | --- | --- | --- |
| `sample_01` | 31.550, 30.720 | 2026-11-18 | water — Lake Burullus, open water | SeaLake (100%) | 104 KB |
| `sample_02` | 31.255, 30.250 | 2026-11-18 | water — Lake Idku, shoreline | SeaLake (90%) | 104 KB |
| `sample_03` | 31.460, 30.370 | 2026-11-18 | water — Rosetta Nile mouth | SeaLake (93%) | 104 KB |
| `sample_04` | 30.050, 31.230 | 2026-11-18 | water — Nile channel through Cairo | River (90%) | 104 KB |
| `sample_05` | 30.950, 31.050 | 2026-09-27 | cropland — irrigated field blocks, east Delta | Pasture (58%) | 104 KB |
| `sample_06` | 31.020, 31.280 | 2026-09-27 | cropland — field blocks near Kafr el-Sheikh | PermanentCrop (58%) | 104 KB |
| `sample_07` | 31.020, 31.420 | 2026-09-14 | cropland — field blocks near Mansoura | Industrial (37%) | 104 KB |
| `sample_08` | 30.900, 31.100 | 2026-10-24 | cropland — Delta farmland | Highway (94%) | 104 KB |
| `sample_09` | 30.790, 31.000 | 2026-09-27 | built-up — Tanta, dense built-up | Residential (100%) | 104 KB |
| `sample_10` | 30.060, 31.250 | 2026-11-18 | built-up — Cairo, dense built-up | Residential (100%) | 104 KB |
| `sample_11` | 31.200, 29.920 | 2026-11-18 | built-up — Alexandria, dense built-up | Residential (71%) | 104 KB |
| `sample_12` | 30.550, 29.600 | 2026-10-12 | bare ground / desert — Western Desert, gravel plain and track | AnnualCrop (98%) | 104 KB |
| `sample_13` | 29.550, 30.450 | 2026-11-11 | bare ground / desert — dune field south of Lake Qarun | AnnualCrop (100%) | 104 KB |
| `sample_14` | 30.450, 29.750 | 2026-10-12 | bare ground / desert — limestone plateau, Western Desert | AnnualCrop (98%) | 104 KB |
| `sample_15` | 31.050, 30.600 | 2026-11-18 | trees / orchards — orchard / tree-crop blocks, central Delta | Highway (39%) | 104 KB |
| `sample_16` | 30.600, 30.500 | 2026-09-17 | trees / orchards — Beheira, tree-crop and field mosaic | PermanentCrop (99%) | 104 KB |

## Read this before judging the predictions

**The "our reading" column is a human reading of the false-colour preview, not ground
truth.** Nobody surveyed these 640 m squares; the labels come from looking at the tile
(NIR-red-green composite) and at the surrounding land cover. Treat them as "what a person
would call this", not as a verified label.

**The model was trained on EuroSAT only** — 10 classes, 27,000 European tiles, 2015-2016.
These tiles are Egyptian, from 2026, at a different sun angle and atmosphere, and three of
the ten EuroSAT classes (`AnnualCrop`, `Pasture`, `PermanentCrop`) have no exact local
equivalent. Disagreement is therefore expected, and it is the point of this folder: it lets
a visitor see where the model holds up and where it does not, instead of only seeing
EuroSAT test tiles it was tuned for.

What the sixteen tiles show, in one paragraph: water and built-up areas are recognised
reliably (lakes and the Nile come back `SeaLake` / `River`, dense city blocks come back
`Residential`); cropland is only partly recognised (`Pasture`, `PermanentCrop`, but also
`Highway` and `Industrial`); bare desert has no matching class at all and is confidently
labelled `AnnualCrop`. That is a fair picture of a model trained on a European benchmark.

## Using a tile without the app

```python
import numpy as np
tile = np.load("samples/sample_01.npy")      # (13, 64, 64) uint16
print(tile.shape, tile.dtype, tile.max())
```

Upload the `.npy` with layout **CHW**, or upload the `.tif` directly — the app converts it.
