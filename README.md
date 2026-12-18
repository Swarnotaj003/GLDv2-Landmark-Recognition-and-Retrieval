# GLDv2 Landmark Recognition and Retrieval

Course project for AI61201 Visual Computing with AI/ML. The repository contains
training and evaluation notebooks for five PyTorch models:

- EfficientNet-B5
- EfficientNet-B6
- EfficientNet-B7
- ResNet-152
- Our DELG variant

Model folders live under `transfer_learning_models/pytorch/` and contain:

- `train_<model>.ipynb`: optional training notebook.
- `inference_<model>.ipynb`: inference-only evaluation notebook.

Datasets, initialization weights, and trained checkpoints are excluded from Git.
Obtain the project artifacts separately before running inference. The notebooks
expect `pretrained_weights/<model>_imagenet.pth` and
`trained_pretrained_transfer_learning/<model>_transfer_learned.pth` in each model
folder; see each notebook's configuration cell for exact paths.

The `our_delg_variant` folder contains the compact DELG-inspired ResNet-18 model
with a 128-D GeM global descriptor and attentive local branch. Its expected
initialization is `resnet18_imagenet.pth`, and its transfer-learned checkpoint is
`our_delg_variant_transfer_learned.pth`.

## Dataset

Provide the GLDv2 subset with `train`, `valid`, and `test` splits. Notebook
configuration defaults to a folder named `GLDv2 (subset)_224x224`; update
`DATASET_ROOT` to your local dataset path. The notebooks use:

- `train` as the retrieval gallery.
- `test` as the default query set.
- `valid` when `QUERY_SPLIT = 'valid'` is selected.

## Installation

From this folder, install the dependencies:

```powershell
python -m pip install -r .\requirements-torch.txt
```

Use a CUDA-enabled PyTorch installation for GPU inference.

## Inference

Open an `inference_<model>.ipynb` notebook, check its dataset and checkpoint
paths, and run all cells after placing the trained weights at the configured
location.

The notebook reports:

```text
Model | Top-1 | Top-5 | Top-10 | mAP@100 | P@100
```

It also saves per-image prediction results, ranked retrieval results, a summary CSV/JSON, and a visualization for one reproducibly random query image under `inference_results/<model>/`.

## Landmark retrieval web application

A FastAPI web application with a plain HTML/CSS/JavaScript frontend serves the DELG-variant checkpoint for image
recognition and retrieval. It lists selectable images from the `test` split,
indexes `train` as the retrieval gallery, and returns top-k predictions and
per-image metrics for the selected test image. This implementation lives under
[webapp/](webapp/) and does not modify the inference notebook.

From the repository root, install and start it with Python 3.10 or newer:

```powershell
python -m pip install -r .\requirements-backend.txt
# Set this if your dataset uses the notebook's default folder name:
$env:LANDMARK_DATASET_ROOT = 'C:\path\to\GLDv2 (subset)_224x224'
python -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
```

The first run computes and caches gallery embeddings. API usage, configuration,
and test instructions are in [webapp/README.md](webapp/README.md); interactive
API docs are available at `http://127.0.0.1:8000/docs`. The browser UI is served
at `http://127.0.0.1:8000/`. Enter a test-image ID, preview it, choose Top K
(1–10), and search to see ranked matches and per-query metrics. No Node.js build
or separate frontend server is needed.

## Validation

The backend test suite uses a stub search engine and does not require the
dataset or trained checkpoint:

```powershell
python -m unittest discover -s webapp\tests -v
```

## Training

The `train_<model>.ipynb` notebooks are included for reproducibility. They first train the classification head and then fine-tune the final backbone stage. Training outputs are written under `trained_outputs/<model>/` when the notebook is run.
