# Deployment

| Piece | File | Host |
| --- | --- | --- |
| Prediction API (FastAPI) | `app/main.py` | Vercel Function (`vercel.json`) |
| Web page (Streamlit) | `app/streamlit_app.py` | Streamlit Community Cloud |

The page never loads the model. It calls the API over HTTP, so the API must be
public and its address must be set on the page as `API_URL`.

## What runs on the function

The API serves the **PCA SmallCNN** path: 13 bands -> StandardScaler -> 4 PCA
components -> CNN -> 10 classes. That whole pipeline is exported to one ONNX
graph, so the function needs `numpy` and `onnxruntime` only: no torch, no
scikit-learn, no joblib.

| Artifact | Path | Tracked? |
| --- | --- | --- |
| Exported graph (served) | `notebooks/outputs/pca/phase3/models/pca_smallcnn.onnx` | yes |
| Torch checkpoint (source of the graph) | `notebooks/outputs/pca/phase3/models/pca_smallcnn_best.pth` | yes |
| Scaler / PCA (already folded into the graph) | `outputs/pca/phase1/*.pkl` | yes |

Rebuild the graph after retraining:

```bash
pip install -r requirements.txt
python -m src.export_onnx        # writes pca_smallcnn.onnx, prints the parity gap
python -m pytest tests/test_prediction_api.py   # includes the parity test
```

`EUROSAT_MS_ONNX_PATH` points the API at a different graph. Setting
`EUROSAT_MS_CHECKPOINT_PATH` or `EUROSAT_MS_HIERARCHICAL_CONFIG_PATH` selects
the torch path instead, which needs the full `requirements.txt`.

## Vercel

1. Push these files to `main`.
2. Import `nhahub/NHA-5-151` in Vercel. `vercel.json` already sets the
   entrypoint, the duration and the install command.
3. Project settings -> Environment Variables (Production):

   | Name | Value |
   | --- | --- |
   | `EUROSAT_MS_PREDICTION_LOG_PATH` | `/tmp/predictions.jsonl` |
   | `EUROSAT_MS_ALLOWED_ORIGINS` | `https://nha-5-151-gmwkbnmcmhrtj6ptdpwzlr.streamlit.app` |

   Both are also in `vercel.json`, but the dashboard values win and survive a
   redeploy.
4. Deploy, then open `https://<project>.vercel.app/health`.

Expected:

```json
{"status": "ok", "model_loaded": true, "detail": "onnxruntime: pca_smallcnn.onnx", "model_mode": "flat"}
```

### What the build does

- `installCommand` installs `requirements-vercel.txt` (fastapi, pydantic,
  numpy, onnxruntime). Without that override Vercel installs the root
  `requirements.txt`, which is the Streamlit app's list and is far too heavy.
  If the build log still shows torch being installed, set the same command in
  Project Settings -> Build & Development Settings -> Install Command.
- `excludeFiles` keeps `cloudflared.exe`, `reports/`, `data/`, `tests/`,
  `outputs/`, the notebooks and the `.pth` checkpoint out of the bundle.
- Uncompressed bundle after those exclusions: about **204 MB**
  (onnxruntime + numpy + sympy + pydantic ≈ 202 MB, graph 1.1 MB, app ≈ 1 MB),
  under the 500 MB Python limit, so no Large Functions beta is needed.

### The filesystem is read-only

Only `/tmp` is writable, and it is per-instance and temporary. The monitoring
log therefore has to go to `/tmp`: with the default path (`outputs/`) every
`/predict` answers 500. That is why `EUROSAT_MS_PREDICTION_LOG_PATH` is set.
The model file is read from the bundle and never written.

## Streamlit Community Cloud

App settings -> **Secrets**:

```toml
API_URL = "https://<project>.vercel.app"
```

Save; the app restarts and the header pill turns to *API ok · model loaded*.
The page also accepts `API_URL` as an environment variable, then
`EUROSAT_MS_API_URL`, then `http://127.0.0.1:8000`.

## Reading the page status

| Pill | Meaning |
| --- | --- |
| API ok · model loaded | everything is wired |
| API up · model not loaded | the API answers but has no model; see `/health` detail |
| API unreachable | wrong `API_URL`, the deployment failed, or it is cold starting |
