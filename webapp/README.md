# Landmark retrieval web application

This FastAPI application serves a plain HTML/CSS/JavaScript interface from
`frontend/` and wraps the existing DELG-variant inference behavior without
changing the notebooks. It uses the trained checkpoint, the `train` split as
the searchable gallery, 224 x 224 ImageNet-normalized inputs, and cosine
similarity over the model's normalized 128-dimensional global descriptors.

## Run locally

Requires Python 3.10 or newer. Node.js and a frontend build step are not required.

The dataset and model weights are not tracked in Git. Obtain the project dataset
and trained DELG-variant checkpoint separately. By default, the backend expects:

```text
GLDv2_subset_224x224/
  train/<landmark_id>/*
  test/<landmark_id>/*
transfer_learning_models/pytorch/our_delg_variant/
  trained_pretrained_transfer_learning/our_delg_variant_transfer_learned.pth
```

The train and test splits must have identical class folders, matching the
checkpoint's class mapping. If your dataset is named `GLDv2 (subset)_224x224`
(the notebook default), set `LANDMARK_DATASET_ROOT` to that location.

From the repository root, install [requirements-backend.txt](../requirements-backend.txt)
and start the API:

```powershell
python -m pip install -r .\requirements-backend.txt
# Optional overrides when the artifacts are stored elsewhere:
$env:LANDMARK_DATASET_ROOT = 'C:\path\to\GLDv2 (subset)_224x224'
$env:LANDMARK_CHECKPOINT_PATH = 'C:\path\to\our_delg_variant_transfer_learned.pth'
python -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
```

The first startup computes the gallery descriptors and stores a local cache at
`.cache/landmark-backend/gallery.npz`. The cache is rebuilt automatically when
the checkpoint or gallery files change. Gallery indexing can take a while and
is faster with a supported CUDA-enabled PyTorch installation.

Open `http://127.0.0.1:8000/docs` for interactive API documentation.
The image browser and search page is served at `http://127.0.0.1:8000/`.
Use this address rather than opening `frontend/index.html` directly: assets,
image URLs, and API requests are served from the same origin.

## Use the interface

1. Wait for the service indicator and model/dataset statistics to load.
2. Enter an ID in the displayed test-image range and select **Preview**.
3. Once the image loads, choose **Top K** (1–10) and select **Search**.
4. Inspect ranked gallery images, cosine similarities, classifier Top-K, and
   retrieval Precision@K. Green landmark names identify relevant matches.

Changing the test-image ID clears the preview and results so you can select a
new query. The page displays API and image-loading failures inline. The footer
also shows fixed evaluation figures supplied with the frontend; these are
separate from the live per-query metrics and are not recomputed by the page.

## API

| Method and path | Purpose |
| --- | --- |
| `GET /health` | Readiness status, model name, and number of indexed gallery images. |
| `GET /api/v1/info` | Model/device details, parameter count, training/gallery/test image counts, class count, and embedding dimension. |
| `GET /api/v1/test-images` | Lists selectable test-set image IDs, landmark labels, and image URLs. |
| `GET /api/v1/test-images/{image_id}/image` | Serves the selected test-set image. |
| `POST /api/v1/search` | Evaluates the selected test image and returns recognition predictions, per-image metrics, and ranked gallery matches. |
| `GET /api/v1/gallery/{image_id}/image` | Serves a retrieved gallery image by its numeric ID. |

The built-in web page lets users enter a test-image ID, preview the selected
query, set top K, and view ranked gallery matches, cosine similarity scores,
and per-query classifier Top-K accuracy alongside retrieval Precision@K. Each
retrieved image is marked relevant when its landmark label matches the query
label. Its footer summarizes model parameters and training, gallery, and test
image counts.

### Search request

`POST /api/v1/search` takes a JSON body. Choose `test_image_id` from
`GET /api/v1/test-images`; `top_k` is optional and must be between 1 and 10
(default: 10).

```json
{
  "test_image_id": 42,
  "top_k": 5
}
```

The backend loads the chosen image and its true label from the configured
`test` split; clients do not upload images or provide labels. Search results
include:

- The true landmark label and the classifier's top-k predictions.
- Per-image recognition `top_1_accuracy` and `top_k_accuracy` (each 0 or 1).
- Retrieval `precision_at_k`, `recall_at_k`, and `average_precision_at_k`
  measured against the true label and training gallery.
- Ranked gallery image IDs, landmark labels, cosine similarities, relevance
  flags, and image URLs.

These are metrics for the selected image, not averages over the test set.
Prediction `score` values are raw ArcFace logits; result `similarity` values are
cosine similarities. Neither is a calibrated probability. Gallery image routes
accept numeric IDs only, not client-provided paths.

## Configuration

All settings are optional when the local artifacts are placed at the default
paths. Relative paths are resolved from the repository root.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `LANDMARK_DATASET_ROOT` | `GLDv2_subset_224x224` | Dataset directory containing `train/` |
| `LANDMARK_CHECKPOINT_PATH` | `transfer_learning_models/pytorch/our_delg_variant/trained_pretrained_transfer_learning/our_delg_variant_transfer_learned.pth` | Trained PyTorch checkpoint |
| `LANDMARK_INDEX_CACHE_PATH` | `.cache/landmark-backend/gallery.npz` | Cached gallery descriptors |
| `LANDMARK_CORS_ORIGINS` | `localhost:3000`, `localhost:5173` (loopback) | Comma-separated browser origins |
| `LANDMARK_DEVICE` | `auto` | `auto`, `cpu`, or `cuda` |
| `LANDMARK_BATCH_SIZE` | `16` | Gallery embedding batch size |
| `LANDMARK_NUM_WORKERS` | `0` | DataLoader worker count |

Only use trusted local checkpoint files; PyTorch checkpoint loading can execute
serialized Python objects.

## Tests

Run the focused backend tests from the repository root:

```powershell
python -m unittest discover -s webapp\tests -v
```

These tests use temporary images and a stub engine for the HTTP routes, including
the frontend page and static assets. They also exercise descriptor normalization
and retrieval metrics without loading the trained checkpoint. To verify actual
model quality, run the app with the real project artifacts and inspect queries
in the browser; stub-engine tests do not establish recognition accuracy.

## Troubleshooting

- **Training gallery folder, test query folder, or checkpoint not found:** check
  the artifact paths above and set the corresponding environment variables.
- **Test split classes or checkpoint mapping do not match:** use the dataset and
  weights from the same training run.
- **Backend unavailable in the page:** check the server console and `/health`.
  Model loading and gallery indexing must finish before requests are served.
- **Page assets return 404:** start Uvicorn from the repository checkout and
  ensure `webapp/frontend/` contains `index.html`, `app.js`, and `styles.css`.
