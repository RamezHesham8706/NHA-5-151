#  Land Type Classification with Sentinel-2 Imagery

**Digital Egypt Pioneers Initiative (DEPI) · AI & Data Science Track · Round 5 · Project 6**
Group `NHA-5-151`

End-to-end land-cover classification on **EuroSAT** (derived from Sentinel-2), covering both **RGB (3-channel)** and **13-band multispectral** inputs: data download, preprocessing, spectral/NDVI analysis, model benchmarking, PCA dimensionality reduction, hierarchical classification, experiment tracking, and a prediction API with a Streamlit UI.

## Team

Ramez Hesham · Malak Mohamed · Rawda Mohamed · Hazem Saadeldin · Walaa Mohamed · Habiba Elshrif

## Highlights

| Experiment | Input | Test accuracy |
| --- | --- | ---: |
| Custom CNN (scratch) | RGB | 87.70% |
| ResNet-18 (scratch) | RGB | 70.81% |
| VGG-16 (scratch) | RGB | 65.46% |
| ResNet-18 (ImageNet, frozen features) | RGB | 92.57% |
| `SmallCNN` baseline | 13 bands | 93.85% |
| `SmallCNN` on Incremental PCA features | 4 PCs | 97.48% |

- EuroSAT: 27,000 images, 64×64 px, 10 classes, split 70/15/15 (18,900 / 4,050 / 4,050).
- PCA reduces 13 bands to 4 components (−69.23% channels) while keeping 95.15% of the variance.
- NDVI alone separates Forest vs. PermanentCrop with AUC = 0.988.

> All results are single-seed (42) runs. The RGB and 13-band baseline results are recorded in `outputs/`; the PCA model results are in `notebooks/outputs/pca/phase3/`. The 13-band baseline and PCA artifacts were produced on earlier development machines, so re-run them locally before treating them as final.

## Project structure

```text
├── app/                  FastAPI prediction API + Streamlit UI + monitoring
│   ├── main.py             API: /health, /predict, /explain, /monitor/status
│   ├── inference.py        PCA predictor loading, .npy decoding, checkpoint contract
│   ├── band_influence.py   per-band influence for /explain and the UI
│   ├── model_service.py    13-band model loading and input preparation
│   ├── monitoring.py       low-confidence / class-dominance alerts
│   ├── schemas.py          Pydantic request/response models
│   ├── streamlit_app.py    web UI that calls the API
│   ├── infrerance1.py      compatibility entry point (re-exports app from main.py)
│   └── assets/classes/     class images used by the UI
├── src/
│   ├── download_eurosat.py     download EuroSAT RGB / MS from Zenodo
│   ├── preprocessing.py        resize, normalize, optional dark-object subtraction
│   ├── dataset.py              RGB loaders (64×64 scratch / 224×224 ImageNet)
│   ├── dataset_ms.py           13-band loader + persisted splits (B8A last)
│   ├── model.py                SmallCNN, ResNet-18, VGG-16 builders
│   ├── architecture_experiments.py   RGB architecture benchmark
│   ├── train.py / evaluate.py  13-band baseline training and evaluation
│   ├── hierarchical_*.py       hierarchical config, data, predictor
│   ├── train_hierarchical.py / evaluate_hierarchical.py
│   ├── compute_band_correlation.py, m2_t02_spectral_variability.py
│   ├── plot_metrics.py, tracking.py (MLflow), aoi_config.py
│   └── test_dataset.py         quick sanity check for loaders/splits
├── notebooks/            EDA, NDVI, PCA, hierarchical walkthroughs
├── outputs/              metrics, confusion matrices, PCA and comparison results
├── reports/              EDA figures/tables, Final_Report.pdf, DEPI team material
├── .streamlit/           Streamlit theme and server config
├── tests/                pytest suite (13 modules, 93 tests)
└── requirements.txt
```

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install notebook               # optional, for the notebooks
```

## Usage

### 1. Download the data

```bash
python src/download_eurosat.py             # RGB  -> data/raw/EuroSAT_RGB
python src/download_eurosat.py --kind ms   # 13-band -> data/raw/EuroSAT_MS
```

Data comes from [Zenodo record 7711810](https://zenodo.org/records/7711810). Raw data is git-ignored. The model checkpoints the API and the reports rely on are tracked: the PCA checkpoint at `notebooks/outputs/pca/phase3/models/pca_smallcnn_best.pth` and the 13-band baseline at `outputs/baseline/best_model.pth`. Only `data/processed/splits.csv` is tracked so everyone uses the same split.

### 2. Preprocess (optional)

```bash
python src/preprocessing.py --input data/raw --output data/processed --size 64 --norm scale
# --norm minmax | --correction dos
```

### 3. 13-band multispectral baseline

Band order in the GeoTIFFs: `B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B8A` (`B8A` is last).

```bash
python -u -m src.train --data-dir data/raw/EuroSAT_MS     # SmallCNN, AdamW, early stopping
python -u -m src.evaluate                                 # test-set metrics + confusion matrix
python src/plot_metrics.py                                # loss/accuracy curves
```

The best checkpoint is saved to `outputs/baseline/best_model.pth`.

### 4. RGB architecture benchmark

```bash
# scratch: cnn, resnet18, vgg16
python -m src.architecture_experiments --models cnn resnet18 vgg16 --epochs 5 --batch-size 64 --seed 42

# transfer learning / fine-tuning
python -m src.architecture_experiments --models resnet18-frozen vgg16-frozen --epochs 5 --seed 42
python -m src.architecture_experiments --models resnet18-finetune vgg16-finetune --epochs 5 --seed 42
```

Each run creates a timestamped folder in `outputs/architecture_comparison/` with histories, confusion matrices, and comparison tables. Pretrained variants resize to 224×224 with ImageNet normalization.

### 5. Hierarchical classification

A two-level classifier that reduces confusion between similar classes:

- **Level 1 (7 classes):** Agriculture, Forest, HerbaceousVegetation, Highway, Industrial, Residential, Water
- **Level 2A:** AnnualCrop / Pasture / PermanentCrop
- **Level 2B:** River / SeaLake
- **Level 3:** routes each prediction to the right sub-model and returns 10-class probabilities

```bash
python -u -m src.train_hierarchical --data-dir data/raw/EuroSAT_MS
python -u -m src.evaluate_hierarchical --data-dir data/raw/EuroSAT_MS
python -m src.hierarchical_predict --input path/to/image.tif
```

### 6. Prediction API and UI

```bash
# PCA model (default): 13 bands -> scaler -> 4 PCA components -> CNN
export EUROSAT_MS_CHECKPOINT_PATH=notebooks/outputs/pca/phase3/models/pca_smallcnn_best.pth
# ...or the hierarchical pipeline (config is written by src.train_hierarchical)
export EUROSAT_MS_HIERARCHICAL_CONFIG_PATH=configs/hierarchical_config.json

uvicorn app.main:app --reload          # http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py     # UI (uses EUROSAT_MS_API_URL)
```

The API serves the exported ONNX graph of the PCA SmallCNN pipeline
(`notebooks/outputs/pca/phase3/models/pca_smallcnn.onnx`), which runs on
onnxruntime alone: rebuild it with `python -m src.export_onnx` after
retraining. The torch checkpoint committed at
`notebooks/outputs/pca/phase3/models/pca_smallcnn_best.pth`. If that file is
missing or invalid the service still starts: `/health` reports `degraded` with
the reason and `/predict` answers 503, so a bad deploy shows the problem
instead of going dark. The loader accepts the 4-channel PCA model only; the
13-band baseline in `outputs/baseline/` is not served by this API. Hierarchical
mode can be selected with a config whose referenced checkpoints exist.
Deployment steps are in [DEPLOY.md](DEPLOY.md).

Without `EUROSAT_MS_CHECKPOINT_PATH`, the API loads
`notebooks/outputs/pca/phase3/models/pca_smallcnn_best.pth`, which is committed
in this repository (regenerate it with `notebooks/02_pca_analysis.ipynb` if it
is ever replaced). The checkpoint must be a plain state dict whose first layer
(`features.0.weight`) takes 4 input channels. The fitted `scaler.pkl` and
`pca_transformer.pkl` are loaded from `outputs/pca/phase1/` (also committed).
On a host, `EUROSAT_MS_CHECKPOINT_URL` makes the API download the checkpoint at
startup instead of reading it from disk, and `EUROSAT_MS_ONNX_PATH` points it at
a different exported graph. Serverless deployment (Vercel) is documented in
[DEPLOY.md](DEPLOY.md).

| Endpoint | Description |
| --- | --- |
| `GET /health` | `ok` or `degraded` + whether a model is loaded |
| `POST /predict` | body: `{"image_base64": "<base64 .npy>", "layout": "CHW"}` with shape 13×64×64 (or 64×64×13 with `"HWC"`); returns class, confidence, probabilities |
| `POST /explain` | same body as `/predict`; returns per-band influence for one tile (1 + 13 forward passes, not recorded by the monitor) |
| `GET /monitor/status` | recent predictions and drift alerts |

Monitoring can be tuned with `EUROSAT_MS_LOW_CONFIDENCE_THRESHOLD` (0.6), `EUROSAT_MS_LOW_CONFIDENCE_RATE_THRESHOLD` (0.2), `EUROSAT_MS_DOMINANCE_THRESHOLD` (0.8), and `EUROSAT_MS_PREDICTION_LOG_PATH`.

### 7. Experiment tracking (MLflow)

Runs are logged locally to `mlruns/`:

```bash
mlflow ui --backend-store-uri ./mlruns     # http://127.0.0.1:5000
```

### 8. Notebooks

```bash
jupyter notebook
```

| Notebook | Topic |
| --- | --- |
| `initial_inspection` | RGB dataset sanity checks |
| `data_collection` | EuroSAT download and setup |
| `01_data_exploration_eurosat_ms` | multispectral EDA: class distribution, spectral signatures, NDVI per class |
| `02_pca_analysis` | Incremental PCA + 4-channel CNN |
| `03_ndvi_per_image` | per-image NDVI and ROC/AUC class separability |
| `04_hierarchical_classification` | hierarchical training, evaluation, prediction |

## Tests

```bash
python -m pytest
```

Tests use synthetic data, so no dataset download or network access is needed.
Last run (Python 3.12, CPU): all tests pass.

## Known limitations

- `src/aoi_config.py` only defines Egypt areas of interest (Nile Delta, Cairo, Aswan, Fayoum); automatic Sentinel-2 scene search/download is not implemented.
- RGB and multispectral pipelines are separate; `resnet18` and `vgg16` accept 3-channel input only.
- Results come from one seed and short training runs (5 epochs for RGB), so they do not show variance across splits.
- `outputs/spectral_signatures_by_class.csv` and `outputs/spectral_signatures.png` mislabel bands 9–13 (wavelength order instead of file storage order). `src/dataset_ms.py` and `reports/tables/mean_spectral_signatures.csv` use the correct order.
- `notebooks/02_pca_analysis.ipynb` contains hardcoded local paths.
- `outputs/hierarchical/main/` holds only `classes.json` and a 4-epoch `metrics.csv`; there are no hierarchical checkpoints or config in the repo, so the hierarchical mode needs `src.train_hierarchical` to be run first.
- `hierarchical_config.py` at the repository root is a stray copy that differs from `src/hierarchical_config.py`; the code imports the `src/` one.

## Data and citation

EuroSAT: [github.com/phelber/EuroSAT](https://github.com/phelber/EuroSAT) · [Zenodo](https://zenodo.org/records/7711810). Please follow the dataset's terms of use when downloading or redistributing it.
