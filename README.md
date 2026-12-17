# GLDv2 Landmark Recognition Submission

This folder is self-contained for the four PyTorch transfer-learning models:

- EfficientNet-B5
- EfficientNet-B6
- EfficientNet-B7
- ResNet-152
- Our DELG variant

Each model folder contains:

- `train_<model>.ipynb`: optional training notebook.
- `inference_<model>.ipynb`: inference-only evaluation notebook.
- `pretrained_weights/<model>_imagenet.pth`: ImageNet initialization weights.
- `trained_pretrained_transfer_learning/<model>_transfer_learned.pth`: transfer-learned checkpoint.

The `our_delg_variant` folder contains the compact DELG-inspired ResNet-18 model with a 128-D GeM global descriptor and attentive local branch. Its included initialization is `resnet18_imagenet.pth`, and its transfer-learned checkpoint is `our_delg_variant_transfer_learned.pth`.

## Dataset

The included `GLDv2 (subset)_224x224` folder contains the `train`, `valid`, and `test` splits. The notebooks use:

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

Open one of the four `inference_<model>.ipynb` notebooks and run all cells. The default checkpoint path is already set to the included transfer-learned weight.

The notebook reports:

```text
Model | Top-1 | Top-5 | Top-10 | mAP@100 | P@100
```

It also saves per-image prediction results, ranked retrieval results, a summary CSV/JSON, and a visualization for one reproducibly random query image under `inference_results/<model>/`.

## Landmark retrieval web application

A standalone FastAPI web application serves the DELG-variant checkpoint for image
recognition and retrieval. It lists selectable images from the `test` split,
indexes `train` as the retrieval gallery, and returns top-k predictions and
per-image metrics for the selected test image. This implementation lives under
[webapp/](webapp/) and does not modify the inference notebook.

From the repository root, install and start it with:

```powershell
python -m pip install -r .\requirements-backend.txt
python -m uvicorn webapp.backend.main:app --host 127.0.0.1 --port 8000
```

The first run computes and caches gallery embeddings. API usage, configuration,
and test instructions are in [webapp/README.md](webapp/README.md); interactive
API docs are available at `http://127.0.0.1:8000/docs`. The browser UI is served
at `http://127.0.0.1:8000/`.

## Training

The `train_<model>.ipynb` notebooks are included for reproducibility. They first train the classification head and then fine-tune the final backbone stage. Training outputs are written under `trained_outputs/<model>/` when the notebook is run.
