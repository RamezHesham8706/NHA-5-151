# Land Type Classification with Sentinel-2 Satellite Imagery

Project 6 for the Digital Egypt Pioneers Initiative (DEPI), AI & Data Science
Track, Round 2 (Group `NHA-5-151`).

This repository implements an end-to-end land-cover classification workflow
for the EuroSAT dataset (derived from Sentinel-2 satellite imagery). It
supports both RGB (3-channel) and multispectral (13-band GeoTIFF) pipelines,
including dataset download utilities, image preprocessing, class-stratified
PyTorch data loaders, an RGB architecture benchmark (`SmallCNN`, ResNet-18,
VGG-16, and ImageNet transfer learning), a 13-band multispectral `SmallCNN`
baseline with early stopping and evaluation, Incremental PCA dimensionality
reduction (`13 -> 4` channels), NDVI separability and spectral signature
exploratory analysis, and local MLflow experiment tracking.

> **Project status:** EuroSAT download, exploratory data analysis, RGB
> architecture benchmarking, 13-band multispectral training/evaluation, and PCA
> dimensionality reduction experiments are available. The Sentinel-2 Egypt AOI
> definitions (`src/aoi_config.py`) and prediction API specification
> (`API_DESIGN.md`) are configuration/design artifacts only; automated
> Sentinel-2 scene search/download and a live API server are not implemented.

## Contents

| Path | Description |
| --- | --- |
| `src/aoi_config.py` | Configuration-only Egypt areas of interest, Sentinel-2 band groups, 6 target land-cover labels, and scene-query preferences |
| `src/download_eurosat.py` | Download and extract the EuroSAT RGB or 13-band multispectral archive from Zenodo |
| `src/preprocessing.py` | Resize, optional dark-object subtraction (`--correction dos`), and normalize RGB or GeoTIFF images into `.npy` files |
| `src/preprocessing_ms.py` | Standalone 13-band GeoTIFF preprocessor with corpus-level dark-object haze removal and `1/10000` scaling |
| `src/dataset.py` | ImageFolder-based train, validation, and test data loaders (RGB, scratch 64×64 and ImageNet 224×224 modes) and split manifest validation |
| `src/dataset_ms.py` | EuroSAT 13-band multispectral loader with reproducible saved train/validation/test splits (`splits.csv`) and `B8A`-last band order |
| `src/split_data.py` | Run and validate the stratified 70/15/15 RGB split; write CSV manifests |
| `src/model.py` | `SmallCNN` (3- or 13-channel), `ResNet-18` (3-channel), and configurable `VGG16Classifier` (3-channel) builders |
| `src/architecture_experiments.py` | Reproducible EuroSAT RGB architecture training, evaluation, comparison, and MLflow logging |
| `src/tracking.py` | Log training parameters, metrics, epoch history, and artifacts to local MLflow (`mlruns/`) |
| `src/compute_band_correlation.py` | Dataset-level 13-band Pearson correlation of per-image band means (train-split-only default via `splits.csv`) |
| `train.py` | Train and evaluate the EuroSAT RGB image classifier (`models/land_type_classifier.pt`) with MLflow logging |
| `src/train.py` | Train the 13-band multispectral `SmallCNN` baseline with AdamW, checkpoint selection, early stopping, and MLflow logging |
| `src/evaluate.py` | Evaluate the saved multispectral checkpoint on the held-out test split with `validate_checkpoint()` contract checks |
| `configs/hierarchical_config.json` | Hierarchy specification mapping the 10 EuroSAT classes into 7 Level 1 categories and 2 Level 2 sub-models (`agriculture`, `water`) |
| `src/hierarchical_config.py` | Hierarchy taxonomy constants (`MAIN_CLASSES`, `AGRICULTURE_CLASSES`, `WATER_CLASSES`) and config validation/I/O helpers |
| `src/hierarchical_dataset.py` | Leakage-free stratified/persisted-split data loaders for `main`, `agriculture`, `water`, and `fine` stages |
| `src/train_hierarchical.py` | Independently train the 13-band Level 1 Main, Level 2A Agriculture, and Level 2B Water `SmallCNN` models |
| `src/evaluate_hierarchical.py` | Evaluate each hierarchical stage, Level 3 end-to-end routing, and per-class/overall comparison against the baseline |
| `src/hierarchical_predict.py` | Level 3 integrated predictor (`HierarchicalPredictor`) and CLI entrypoint for single-image inference |
| `app/` | FastAPI prediction API (`app/main.py`, `app/schemas.py`, `app/inference.py`, `app/monitoring.py`) and Streamlit UI (`app/streamlit_app.py`) supporting flat and hierarchical modes |
| `src/test_dataset.py` | Quick sanity check for the multispectral loaders and saved splits |
| `src/plot_metrics.py` | Plot training and validation loss/accuracy curves from `outputs/baseline/metrics.csv` |
| `API_DESIGN.md` | Proposed prediction REST API endpoints (`GET /health`, `POST /predict`) and payload formats (design only) |
| `notebooks/initial_inspection.ipynb` | Initial RGB dataset inspection notebook |
| `notebooks/data_collection.ipynb` | Notebook for EuroSAT download and workspace setup |
| `notebooks/01_data_exploration_eurosat_ms.ipynb` | Multispectral exploration, per-class spectral signatures, and NDVI bar chart |
| `notebooks/02_data_exploration_eurosat_ms.ipynb` | Extended multispectral EDA: 300-file audit, RGB composites, individual bands, histograms, and single-image correlation |
| `notebooks/02_pca_analysis.ipynb` | 3-phase Incremental PCA analysis, 2D class scatter visualization, and 4-channel `PCASmallCNN` experiment |
| `notebooks/03_ndvi_per_image.ipynb` | Full-dataset (27,000-image) per-image NDVI distribution and ROC/AUC class-pair separability analysis |
| `notebooks/04_hierarchical_classification.ipynb` | Interactive walkthrough for hierarchical training, evaluation/comparison, and Level 3 single-image prediction |
| `data/processed/splits.csv` | Saved multispectral 70/15/15 train/val/test assignments (`18,900 / 4,050 / 4,050`, paths relative to the dataset root) |
| `docs/walaa_milestone1.md` | Milestone 1 RGB split validation and class balance record |
| `outputs/` | Exported exploration tables/charts, historical MS baseline & evaluation artifacts, PCA Phase 1–2 artifacts, and RGB comparison runs (`outputs/architecture_comparison/`) |
| `notebooks/outputs/pca/phase3/` | Phase 3 `PCASmallCNN` training history, metrics JSON, baseline comparison CSV, and comparison figure |
| `reports/` | EDA figures (`reports/figures/`), summary tables (`reports/tables/`), Milestone 1 EDA report, band correlation interpretation, and M2 handoff |
| `Final_Report/` | Final academic submission report (`Final_Report.pdf` and editable Markdown/HTML sources) |
| `tests/` | Automated test suite (8 test modules, 36 test cases) covering downloader, preprocessing, MS loaders, band correlation, model wiring, RGB shortlist, and MLflow tracking |
| `temp_verify.py` | Historical scratch verification script (kept as-is; contains developer-specific local paths) |

## Requirements & Technologies

- Python 3.10 or newer
- Core packages listed in [`requirements.txt`](requirements.txt):
  - **Deep learning & vision:** `torch`, `torchvision>=0.13`, `pillow`, `opencv-python`
  - **Geospatial & array processing:** `rasterio`, `numpy`, `pandas`, `scikit-learn`, `joblib`
  - **Visualization & tracking:** `matplotlib`, `seaborn`, `mlflow`
- Optional tools for notebooks and testing: `notebook` (Jupyter) and `pytest`

The architecture shortlist uses the `torchvision` weight-enum API for explicit
ImageNet transfer learning (`torchvision>=0.13`); MLflow remains the project's
local experiment tracker.

## Setup

Create and activate a virtual environment, then install the project
dependencies.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install notebook pytest
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install notebook pytest
```

`notebook` and `pytest` are for interactive notebook work and running the test
suite, and are not listed as core runtime dependencies in `requirements.txt`.

## Download EuroSAT

The downloader supports the RGB and multispectral archives. By default, it
downloads and extracts the RGB archive into `data/raw/EuroSAT_RGB`:

```bash
python src/download_eurosat.py
```

Download the 13-band multispectral version instead:

```bash
python src/download_eurosat.py --kind ms
```

The older `--ms` flag is also supported:

```bash
python src/download_eurosat.py --ms
```

To choose a different extraction directory or provide a mirror URL:

```bash
python src/download_eurosat.py --kind rgb --output_dir ./data/custom/EuroSAT_RGB
python src/download_eurosat.py --kind ms --download_url https://example.com/EuroSAT_MS.zip
```

The default archives are hosted on
[Zenodo record 7711810](https://zenodo.org/records/7711810). The downloader
stores each ZIP beside its extraction directory. Downloaded data and model
checkpoints (`*.pth`, `*.pt`) are not included in Git; the `.gitignore` excludes
raw, interim, and processed data (the saved multispectral split manifest
`data/processed/splits.csv` is kept in Git on purpose so every run reuses the
same split).

## Preprocess images

Convert the supported JPEG, PNG, and GeoTIFF files under an input directory to
resized, normalized `.npy` arrays while preserving their folder structure:

```bash
python src/preprocessing.py --input data/raw --output data/processed --size 64 --norm scale
```

Use `--norm minmax` to stretch each image band to 0–1, or `--correction dos` to
apply simple 1st-percentile dark-object subtraction before resizing and
normalization. The default scaling uses `255` for 8-bit images and `10,000` for
Sentinel-2 reflectance.

### Expected image-folder layout

`src/dataset.py` uses `torchvision.datasets.ImageFolder`. It expects the
directory passed as `data_dir` to contain one subdirectory per class, with
images inside each class directory:

```text
data/raw/EuroSAT_RGB/
  AnnualCrop/
    image_1.jpg
  Forest/
    image_2.jpg
  ...
```

Some archive versions may extract into an additional nested `EuroSAT_RGB/`
directory. `src/dataset.py` automatically resolves both layouts when
`_resolve_data_dir()` is used, or you can pass the nested class-folder
directory directly as `data_dir`.

## Multispectral pipeline (13-band)

The multispectral pipeline uses its own modules so the RGB utilities above
stay untouched: `src/preprocessing_ms.py`, `src/dataset_ms.py`, `src/train.py`,
and `src/evaluate.py`.

### Expected multispectral dataset layout & band order

`src/dataset_ms.py` reads the 13-band GeoTIFFs using `rasterio`, or saved
NumPy `.npy`/`.npz` arrays. It accepts a dataset root or a containing
directory and searches nested directories for the class folders:

```text
data/raw/EuroSAT_MS/
  EuroSAT_MS/
    AnnualCrop/
      image_1.tif
    Forest/
      image_2.tif
    ...
```

If the archive extracts with an extra nested directory, `resolve_data_dir()`
finds the directory containing the class folders. Raw reflectance values
(`max > 1.0`) are divided by `10000.0` when loaded and clipped to `[0, 1]`;
values already in the `0–1` range are left unchanged. Training samples receive
spatial-only random horizontal/vertical flips and 90°/180°/270° rotations
(preserving spectral band alignment across all 13 bands).

EuroSAT_MS `.tif` files store the 13 Sentinel-2 bands in the order
`B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B8A` (`B8A` is
stored last, at index 12), matching `SENTINEL2_BAND_ORDER` in
`src/dataset_ms.py`.

Preprocess the raw GeoTIFFs (optional; the loaders can also read `.tif`
directly):

```bash
python src/preprocessing_ms.py
```

### Train

```bash
python -u -m src.train --data-dir data/raw/EuroSAT_MS
```

Training creates `data/processed/splits.csv` on the first run and reuses it
afterward, so every teammate trains and evaluates on the same 70/15/15
stratified sample assignments (`18,900` train / `4,050` val / `4,050` test).
The repository ships the `splits.csv` used for the recorded baseline.
`src/train.py` uses `SmallCNN(in_channels=13)` (292,074 parameters), `AdamW`
(`lr=1e-3`, `weight_decay=1e-4`), and `CrossEntropyLoss`. The best checkpoint is
selected by validation loss with early stopping (`patience=5`,
`min_delta=1e-4`) and saved to `outputs/baseline/best_model.pth` together with
`classes.json`, `metrics.csv`, and `metrics.json`. Runs are logged to local
MLflow by default (pass `--no-tracking` to disable).

Sanity-check the loaders and saved splits without training:

```bash
python src/test_dataset.py
```

### Evaluate

```bash
python -u -m src.evaluate
```

Evaluation loads `outputs/baseline/best_model.pth` and `data/processed/splits.csv`,
validates the checkpoint contract via `validate_checkpoint()` (checking model
name, channel count, class list order/count, and tensor shapes), and writes
`evaluation_summary.json`, `classification_report.csv`, `confusion_matrix.csv`,
and `confusion_matrix.png` under `outputs/evaluation/`. Plot the training
curves with:

```bash
python src/plot_metrics.py
```

> **Baseline metrics:** the artifacts under `outputs/baseline/` and
> `outputs/evaluation/` were produced during earlier development on a previous
> working machine and were copied here for continuity (the `.pth` checkpoint
> itself is excluded from Git by `.gitignore`). They record a 10-epoch CPU run
> (best epoch 5, early stopping triggered at epoch 10) with **93.65%** best
> validation accuracy, **93.85%** held-out test accuracy (`0.1862` test loss),
> **93.62%** macro F1, and **93.87%** weighted F1 across 4,050 test images.
> Treat these recorded numbers as historical until re-trained and verified
> locally.

## Hierarchical Multispectral Classification (Level 1 + Sub-models)

To reduce confusion between visually similar agricultural categories (`AnnualCrop`, `Pasture`, `PermanentCrop`) and water categories (`River`, `SeaLake`), the 13-band multispectral pipeline includes a two-level hierarchical classifier configured in [`configs/hierarchical_config.json`](configs/hierarchical_config.json):

- **Level 1 (`main`, 7 classes):** `Agriculture` (`AnnualCrop`, `Pasture`, `PermanentCrop`), `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Residential`, and `Water` (`River`, `SeaLake`).
- **Level 2A (`agriculture`, 3 classes):** Specialized `SmallCNN` trained only on `AnnualCrop`, `Pasture`, and `PermanentCrop`.
- **Level 2B (`water`, 2 classes):** Specialized `SmallCNN` trained only on `River` and `SeaLake`.
- **Level 3 (Integrated Prediction):** Routes `Agriculture` predictions to the Agriculture sub-model, `Water` predictions to the Water sub-model, preserves direct predictions for the remaining 5 classes, and computes calibrated 10-class joint probabilities.

All three models reuse `src/dataset_ms.py` preprocessing (`64×64×13`, `[0, 1]` scaling, spatial-only training augmentation) and the exact persisted `data/processed/splits.csv` train/validation/test partitions to prevent data leakage.

```bash
# Train Level 1 Main, Level 2A Agriculture, and Level 2B Water models
python -u -m src.train_hierarchical --data-dir data/raw/EuroSAT_MS

# Evaluate all stages, end-to-end Level 3 routing, and baseline comparison
python -u -m src.evaluate_hierarchical --data-dir data/raw/EuroSAT_MS

# Predict one 13-band GeoTIFF or .npy patch
python -m src.hierarchical_predict --input data/raw/EuroSAT_MS/EuroSAT_MS/PermanentCrop/PermanentCrop_1.tif
```

To serve the hierarchical pipeline through the FastAPI and Streamlit apps (`app/main.py`, `app/streamlit_app.py`), set `EUROSAT_MS_HIERARCHICAL_CONFIG_PATH=configs/hierarchical_config.json` before starting `uvicorn` (existing `EUROSAT_MS_CHECKPOINT_PATH` flat-model serving remains unchanged).

## PCA dimensionality reduction (13 -> 4 bands)

`notebooks/02_pca_analysis.ipynb` evaluates pixel-level Incremental PCA fitted
strictly on the persisted training split (`18,900` images, `77,414,400`
pixels) from `data/processed/splits.csv` after `StandardScaler` normalization:

- **Phase 1 (`outputs/pca/phase1/`):** First 3 PCs explain **91.08%** variance,
  4 PCs explain **95.15%** variance (PC1: 57.76%, PC2: 26.34%, PC3: 6.99%,
  PC4: 4.07%), and 7 PCs explain **99.33%** variance.
- **Phase 2 (`outputs/pca/phase2/`):** 2D scatter visualization of PC1 vs PC2
  (84.09% variance explained) across all 27,000 image means.
- **Phase 3 (`notebooks/outputs/pca/phase3/`):** Trains a 4-channel
  `PCASmallCNN` (`AdamW`, `lr=1e-3`, `weight_decay=1e-4`, `batch_size=32`,
  `patience=5`) on the same `splits.csv` partition for 26 epochs (best epoch
  21), achieving **97.48%** test accuracy and **0.0738** test loss with a
  **69.23%** reduction in input channels (`13 -> 4`).

## Spectral band correlation & NDVI analysis

- **Dataset-level band correlation (`src/compute_band_correlation.py`):**
  Computes Pearson correlation across per-image band means using the real
  `EuroSAT_MS` dataset. Defaults to `--split train` (via `data/processed/splits.csv`)
  to prevent validation/test leakage; `--split all` provides a disclosed
  report-only mode:

  ```bash
  python -m src.compute_band_correlation --data-dir data/raw/EuroSAT_MS --max-per-class 300 --seed 42
  ```

  See [`reports/band_correlation_interpretation.md`](reports/band_correlation_interpretation.md)
  for the verified interpretation of the single-image pixel-level correlation
  baseline (`reports/tables/sample_band_correlation.csv`).

- **Per-image NDVI & ROC/AUC separability (`notebooks/03_ndvi_per_image.ipynb`):**
  Computes pixel-wise `(B08 - B04) / (B08 + B04)` across all 27,000
  multispectral images (`outputs/ndvi_per_image.csv`, `outputs/ndvi_by_class.csv`,
  `reports/figures/ndvi_per_image_boxplot.png`) and evaluates single-feature
  ROC/AUC separation (`outputs/ndvi_separation.csv`):
  - `Forest` vs `AnnualCrop`: AUC = **0.960** (balanced accuracy 0.921)
  - `Forest` vs `PermanentCrop`: AUC = **0.988** (balanced accuracy 0.957)
  - `Pasture` vs `AnnualCrop`: AUC = **0.913** (balanced accuracy 0.850)
  - `Pasture` vs `PermanentCrop`: AUC = **0.951** (balanced accuracy 0.873)

## Explore the data

Start Jupyter from the repository root:

```bash
jupyter notebook
```

Then open a notebook under `notebooks/`:
- `initial_inspection.ipynb`: Initial RGB file readability and class-count checks
- `data_collection.ipynb`: EuroSAT download and path verification
- `01_data_exploration_eurosat_ms.ipynb`: Class distribution, spectral signatures, and mean NDVI per class
- `02_data_exploration_eurosat_ms.ipynb`: 300-file MS audit, RGB composites, 13 individual band plots, band histograms, 30-image/class spectral signatures, single-image pixel correlation, and sample NDVI
- `02_pca_analysis.ipynb`: Incremental PCA fitting, 2D visualization, and 4-channel `PCASmallCNN` training/comparison
- `03_ndvi_per_image.ipynb`: Full-dataset per-image NDVI statistics and vegetation-vs-crop ROC/AUC analysis
- `04_hierarchical_classification.ipynb`: Hierarchical Level 1 + Agriculture/Water sub-model training, evaluation, and Level 3 inference

EuroSAT contains 27,000 labeled 64×64 images across 10 classes (`AnnualCrop`,
`Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`,
`PermanentCrop`, `Residential`, `River`, and `SeaLake`).

## Python utilities

Run the reproducible 70/15/15 split summary and validation from the repository
root:

```bash
python src/split_data.py
```

The script writes train, validation, and test CSV manifests under
`data/processed/splits/seed_42/`; image paths are relative to the selected
ImageFolder root. It preserves the raw images and checks class balance and
split overlap. An archived copy of the seed-42 RGB split manifests is also
stored at `outputs/architecture_comparison/rgb_split_seed_42/`. See
[`docs/walaa_milestone1.md`](docs/walaa_milestone1.md) for the measured class
counts and contribution details.

These manifests are for the RGB ImageFolder dataset. They are separate from
the multispectral `data/processed/splits.csv` manifest used by the 13-band
pipeline.

Create train, validation, and test loaders from an ImageFolder-compatible
dataset:

```python
from src.dataset import get_loaders

train_loader, val_loader, test_loader, class_names = get_loaders(
    data_dir="data/raw/EuroSAT_RGB/EuroSAT_RGB",
    batch_size=64,
    seed=42,
)
```

The split is stratified by class (70% train, 15% validation, 15% test). Training
images receive random horizontal/vertical flips and 90° rotation; validation
and test images use only tensor conversion and normalization. The loader
returns the class names in ImageFolder order.

Build one of the available models for the desired number of classes:

```python
from src.model import build_model

model = build_model("cnn", num_classes=len(class_names))
# 13-band multispectral CNN:
ms_model = build_model("cnn", num_classes=len(class_names), in_channels=13)
# Or use a 3-channel ResNet-18 or VGG-16 model:
model = build_model("resnet18", num_classes=len(class_names))
model = build_model("vgg16", num_classes=len(class_names), pretrained=True, freeze_features=True)
```

The legacy RGB training command (`train.py`) retains its `pretrained=None`
ResNet-18 weight-loading behavior. The architecture comparison runner uses
explicit scratch or pretrained settings instead.

## RGB model architecture shortlist

The shortlist uses the same class mapping and held-out split for each
architecture:

- **Custom CNN (`cnn`)** reuses `SmallCNN` and supports both three-channel RGB
  and the 13-channel multispectral model API.
- **ResNet-18 (`resnet18`)** uses torchvision and supports scratch training or
  ImageNet initialization (3-channel RGB only).
- **VGG-16 (`vgg16`)** reuses torchvision's convolutional feature layout with a
  configurable compact classifier instead of its large default fully
  connected layers (3-channel RGB only).
- **Frozen transfer variants** (`resnet18-frozen`, `vgg16-frozen`) initialize
  from ImageNet and train only the replacement 10-class head.
- **Fine-tuning variants** (`resnet18-finetune`, `vgg16-finetune`) start from
  ImageNet weights and update the full model.

Pretrained runs resize inputs to 224×224 and use ImageNet normalization;
scratch runs retain the existing RGB transforms and native 64×64 image size.
Scratch learning rate defaults to `0.001`; pretrained variants default to
`0.0001`. VGG classifier width and dropout can be set with
`--vgg-hidden-units` and `--vgg-dropout`.

Generate and validate the RGB split manifests first if you want comparisons
to reuse the saved sample assignments:

```bash
python src/split_data.py
```

By default, the experiment runner uses
`data/processed/splits/seed_<seed>/` when all three RGB manifests are present.
If they are absent, it creates the same deterministic, stratified 70/15/15
split from the selected seed. A custom manifest directory can be supplied
with `--split-manifest-dir` (e.g., `outputs/architecture_comparison/rgb_split_seed_42`).
Manifest paths and class labels are checked against the selected ImageFolder
dataset; the multispectral `splits.csv` is never used for RGB.

Run the three scratch baselines:

```bash
python -m src.architecture_experiments --models cnn resnet18 vgg16 --epochs 5 --batch-size 64 --seed 42
```

Run transfer learning or fine-tuning:

```bash
python -m src.architecture_experiments --models resnet18-frozen vgg16-frozen --epochs 5 --batch-size 64 --seed 42
python -m src.architecture_experiments --models resnet18-finetune vgg16-finetune --epochs 5 --batch-size 64 --seed 42
```

For a quick smoke run, select one model and reduce the workload:

```bash
python -m src.architecture_experiments --models cnn --epochs 1 --batch-size 8 --seed 42
```

Each invocation creates a new timestamped directory under
`outputs/architecture_comparison/` with model checkpoints, epoch history,
confusion matrices, JSON metrics, and sorted CSV/JSON comparison tables.
Reported metrics include accuracy, macro and weighted precision/recall/F1,
training duration, parameter counts, and checkpoint size. The best
validation-loss checkpoint is evaluated on the held-out test split once.
Each architecture has a separate run in the
`eurosat-land-cover-classification` MLflow experiment.

### Verified RGB experiment results

The following runs used EuroSAT RGB, seed 42, a stratified 70/15/15 split
(18,900/4,050/4,050 samples), five epochs, and the checkpoint with the lowest
validation loss. Test metrics below are from that selected checkpoint's single
held-out evaluation. All times are CPU training-loop durations.

| Configuration | Best epoch | Validation accuracy / loss | Test accuracy / loss | Test macro F1 | Parameters (total / trainable) | Training time | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Custom CNN, scratch | 5 | 87.90% / 0.3609 | 87.70% / 0.3599 | 87.37% | 289,194 / 289,194 | 29.6 min | Complete |
| ResNet-18, scratch | 4 | 69.63% / 0.8733 | 70.81% / 0.8278 | 70.33% | 11,181,642 / 11,181,642 | 33.5 min | Complete |
| VGG-16, scratch | 5 | 64.84% / 0.9005 | 65.46% / 0.8919 | 59.78% | 14,982,474 / 14,982,474 | 128.8 min | Complete |
| ResNet-18, ImageNet frozen features | 5 | 92.30% / 0.2442 | 92.57% / 0.2357 | 92.20% | 11,181,642 / 5,130 | 82.6 min | Complete |

Validation metrics are from each run's best-validation-loss epoch; test
metrics are reported separately and were not used for checkpoint selection.
Per-class precision, recall, and F1, confusion matrices, epoch histories, and
full metric records are in each run directory under
`outputs/architecture_comparison/` (`.pth` checkpoint files are excluded from
Git). The scratch outputs are in `run_20261118T211441Z/`, and the completed
frozen transfer run is in `transfer_resnet18_frozen/run_20261119T004031Z/`.

The observed results favor ResNet-18 frozen transfer for predictive
performance on this split: it improved test accuracy by 4.86 percentage
points and macro F1 by 4.83 points over the CNN baseline, while training only
5,130 of its 11.18 million parameters. The CNN remains the compact option
(289,194 parameters and a 1.12 MB checkpoint) and completed faster on
this CPU. These results cover one seed and five epochs; they do not establish
performance over repeated splits or longer training.

An earlier incomplete ResNet-18 fine-tuning attempt (`transfer_resnet18_finetune`)
only saved a checkpoint without producing history, test metrics, comparison
output, or an MLflow run, and its `.pth` directory is not present in this
repository snapshot.

To reproduce the standard scratch comparison (with EuroSAT RGB available at
the default dataset path), first create the seed-42 RGB manifests and then run:

```bash
python src/split_data.py
python -m src.architecture_experiments --models cnn resnet18 vgg16 --epochs 5 --batch-size 64 --seed 42
```

To reproduce the completed frozen ResNet-18 configuration with a saved RGB
manifest:

```bash
python -m src.architecture_experiments --models resnet18-frozen --epochs 5 --batch-size 8 --learning-rate 0.0001 --seed 42 --split-manifest-dir data/processed/splits/seed_42
```

Pretrained runs resize images to 224×224 and use ImageNet normalization. Run
directories are timestamped, so reruns create new outputs and MLflow runs
rather than replacing the historical results above.

## Train and track a model (RGB)

Download and extract EuroSAT RGB if it is not already available:

```bash
python src/download_eurosat.py
```

Train the default CNN for five epochs using the existing stratified data
loaders. The script saves the checkpoint under `models/` and logs the final
training, validation, and test metrics to a local MLflow experiment:

```bash
python train.py
```

Optional arguments let you select another supported model or adjust the
training settings:

```bash
python train.py --model cnn --epochs 5 --batch-size 64 --learning-rate 0.001 --seed 42
```

MLflow uses the project-local `mlruns/` directory; it does not require a
remote tracking server. The tracking module opts in to MLflow's local file
store for recent MLflow versions. Install dependencies with
`pip install -r requirements.txt`, then launch the local results browser:

```bash
mlflow ui --backend-store-uri ./mlruns
```

Open `http://127.0.0.1:5000` to view the `eurosat-land-cover-classification`
experiment, its recorded parameters and metrics, and the saved checkpoint
artifact. The proposed prediction API is described in
[`API_DESIGN.md`](API_DESIGN.md); no API server is included.

## Tests

Run the automated test suite from the repository root:

```bash
python -m pytest
```

The `tests/` directory contains 8 test files (36 test cases) using synthetic
and monkeypatched fixtures (no real EuroSAT download or network access
required):
- `test_project.py`: Downloader CLI/URL/extraction and `build_model("cnn")`
- `test_preprocessing.py`: Preprocessing CLI, resizing, scaling, min-max, and dark-object subtraction
- `test_dataset_ms.py`: 13-band MS loader, `SENTINEL2_BAND_ORDER` (`B8A` last), scaling, deterministic splits, spatial-only augmentation
- `test_compute_band_correlation.py`: Planted-signal correlation recovery, train-split exclusion of val/test, failure on missing/stale splits
- `test_model_wiring.py`: `in_channels` pass-through, 13-band `SmallCNN`, offline ResNet-18, `validate_checkpoint()` guards
- `test_architecture_shortlist.py`: One-batch training for `cnn`/`resnet18`/`vgg16`, feature freezing, 224×224 pretrained loaders, RGB split manifests, evaluation metrics
- `test_tracking.py` & `test_train_tracking.py`: MLflow parameter/metric/history/artifact logging, `--no-tracking`, and best-effort error resilience
- `test_hierarchical.py`: Hierarchy config validation, leakage-free stage splits, Level 3 routing and probability calibration, synthetic end-to-end train/eval, and FastAPI hierarchical mode

## Outputs & Final Report

- `outputs/`: Historical MS baseline (`outputs/baseline/`), MS evaluation (`outputs/evaluation/`), RGB architecture comparisons (`outputs/architecture_comparison/`), PCA Phase 1–2 outputs (`outputs/pca/`), and spectral/NDVI tables and plots.
- `notebooks/outputs/pca/phase3/`: PCA Phase 3 `PCASmallCNN` training history, metrics JSON, and baseline comparison table/chart.
- `reports/`: Exploratory figures, tables, Milestone 1 report, band correlation interpretation, and M2 handoff.
- `Final_Report/`: Comprehensive academic final report (`Final_Report.pdf` and editable source files).

## Known limitations

- **AOI config and API design are non-executable specs:** `src/aoi_config.py`
  (6 Egypt land-cover classes) and `API_DESIGN.md` are configuration/design
  documents only; automated Sentinel-2 scene fetching and a REST prediction
  service are not implemented.
- **Data and checkpoints excluded from Git:** Raw imagery (`data/raw/`), model
  weights (`*.pth`, `*.pt`), and local `mlruns/` are excluded by `.gitignore`.
  Scripts such as `src.evaluate` and `src.compute_band_correlation` require
  local EuroSAT data (and a trained `best_model.pth` checkpoint for evaluation).
- **Historical artifacts:** The recorded 13-band MS baseline (`outputs/baseline/`,
  `outputs/evaluation/`) and PCA Phase 1–3 artifacts were generated on earlier
  development machines (`C:\Users\HP\...`); `outputs/architecture_comparison/transfer_resnet18_finetune/`
  is absent from this repository snapshot.
- **Spectral signature CSV band-label ordering:** In
  `notebooks/01_data_exploration_eurosat_ms.ipynb`, cells 52–61 labeled the 13
  EuroSAT_MS bands using wavelength order (`B08, B8A, B09, B10, B11, B12`)
  rather than the actual GeoTIFF storage order (`B08, B09, B10, B11, B12, B8A`),
  shifting columns 9–13 in `outputs/spectral_signatures_by_class.csv` and
  `outputs/spectral_signatures.png`. `src/dataset_ms.py`,
  `notebooks/02_data_exploration_eurosat_ms.ipynb`, and
  `reports/tables/mean_spectral_signatures.csv` (band indices 1–13) reflect the
  verified file storage order.
- **Separate RGB and MS entry points:** RGB (`train.py`,
  `src/architecture_experiments.py`) and 13-band MS (`src/train.py`,
  `src/evaluate.py`) remain separate pipelines; `resnet18` and `vgg16` in
  `src/model.py` currently accept 3-channel inputs only.
- **Notebook path conventions:** `notebooks/02_pca_analysis.ipynb` contains
  hardcoded local machine paths in several setup cells and wrote Phase 3 outputs
  to `notebooks/outputs/pca/phase3/` via a relative path.

## Data and citation

EuroSAT is a land-use and land-cover dataset derived from Sentinel-2 satellite
imagery. See the
[EuroSAT project page](https://github.com/phelber/EuroSAT) and the
[Zenodo dataset record](https://zenodo.org/records/7711810) for dataset
information and citation details. Review and follow the dataset's terms of use
when downloading or redistributing it.
