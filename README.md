# Clothing Image Classification

Predicting the category of a clothing photo out of ten classes, with transfer learning from MobileNetV2 in PyTorch. This is the Module 8 project from [DataTalksClub's Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp), following its [PyTorch workshop](https://github.com/DataTalksClub/machine-learning-zoomcamp/tree/main/08-deep-learning/pytorch).

## Problem

Given a photo of one piece of clothing, say which of ten categories it is: dress, hat, longsleeve, outwear, pants, shirt, shoes, shorts, skirt, t-shirt. The model is a frozen ImageNet MobileNetV2 with a small trainable head on top.

## Dataset

- [clothing-dataset-small](https://github.com/alexeygrigorev/clothing-dataset-small): 213 MB of jpgs in ten class folders, pre-split into train (3,068 images), validation (341) and test (372).
- Not committed to this repository; the clone command is in "How to run". The notebook expects the folder `clothing-dataset-small/` next to `notebook.ipynb`.
- The workshop never scores the test split, so every number here is validation accuracy.

## Approach

1. Environment: Python 3.12, PyTorch 2.9.1+cu128 and torchvision 0.24.1+cu128 on a local NVIDIA RTX 5060 Laptop GPU (8 GB), managed with uv.
2. Load one pants photo with PIL, resize it to 224 by 224 and print the numpy shape: (224, 224, 3).
3. Try the pre-trained MobileNetV2 (ImageNet, 1,000 classes) with its transforms (resize 256, centre crop 224, ImageNet normalisation); its top 5 for the pants photo is jean, suit, cardigan, sweatshirt, overskirt.
4. Transfer learning setup: a `ClothingDataset` class, transforms Resize 224 + ToTensor + normalise, `DataLoader` with batch size 32; freeze the MobileNetV2 base, replace its classifier with `nn.Identity()`, add global average pooling and one linear layer from 1280 features to 10 classes.
5. First run with Adam at lr=0.01 for 10 epochs: best validation accuracy 0.7683 (epoch 1) while training accuracy climbs to 0.87, so the model overfits.
6. Learning-rate sweep over 0.0001, 0.001, 0.01 and 0.1, 10 epochs each: 0.001 is the best (0.8182); 0.0001 is too slow (0.7419), 0.01 is noisy (0.7801), 0.1 diverges (train loss 12.15 at epoch 1).
7. Checkpointing: save `mobilenet_v2_{epoch:02d}_{val_acc:.3f}.pth` whenever validation accuracy improves; best 0.8152 at epoch 5.
8. Inner layer: try sizes 10, 100 and 1000; 10 underfits (0.6686), 100 gives 0.8123, 1000 gives 0.8211 but with a bigger train/validation gap. Keep 100.
9. Dropout: try 0.0, 0.2, 0.5 and 0.8; 0.2 reaches 0.8211 and ends higher than 0.0 (0.8123 against 0.7977), 0.5 is slower (0.8065), 0.8 barely learns (0.6481). Keep 0.2.
10. Augmentation for training only (`RandomRotation(10)`, `RandomResizedCrop(224, scale=(0.9, 1.0))`, `RandomHorizontalFlip()`), rebuild the loaders, then train the final model for 50 epochs at lr=0.001 with size_inner=100 and dropout 0.2.
11. Load the newest checkpoint, predict the pants photo from `http://bit.ly/mlbookcamp-pants`, then export the model to ONNX.

## Results

| Stage | Best validation accuracy |
|---|---:|
| Simple head, lr 0.01, 10 epochs | 0.7683 |
| lr sweep, lr 0.001, 10 epochs | 0.8182 |
| Checkpointing run, lr 0.001 | 0.8152 |
| Inner layer 100 | 0.8123 |
| Inner layer 100 + dropout 0.2 | 0.8211 |
| Final: inner 100, dropout 0.2, augmentation, 50 epochs | **0.8387** (epoch 13) |

The final run peaks at 0.8387 (training accuracy 0.8426, validation loss 0.5474) and then overfits down to 0.7830 by epoch 50 (training accuracy 0.9172); the best checkpoint is `mobilenet_v2_13_0.839.pth`. Reloaded, it puts pants first on the URL photo: logit 6.962296009063721, then dress 2.613102436065674, shorts 0.4749995172023773, outwear 0.1594119668006897.

The ONNX export is `clothing_classifier_mobilenet_v2.onnx`: 10,558,860 bytes, 172 nodes, opset 20, input `input` [batch_size, 3, 224, 224], output `output` [batch_size, 10]; `onnx.checker` passes.

## Project structure

```
clothing-image-classification/
├── notebook.ipynb          # the whole workshop: data, transfer learning, tuning, export
├── pyproject.toml          # dependencies
├── uv.lock
├── .python-version         # 3.12
├── .gitignore
├── imagenet_classes.txt    # the 1,000 ImageNet labels (the notebook downloads it if missing)
└── README.md
```

Not in git, created by the notebook: `clothing-dataset-small/` (the images), `mobilenet_v2_*.pth` (checkpoints, about 9 MB each) and `clothing_classifier_mobilenet_v2.onnx` (10.6 MB).

## How to run

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and the dataset cloned next to the notebook:

```bash
git clone --depth 1 https://github.com/alexeygrigorev/clothing-dataset-small.git
uv sync
```

Open `notebook.ipynb` in VS Code (or Jupyter) and run all cells. On the GPU the full notebook takes about an hour, because it replays every experiment (about 180 training epochs). It runs on CPU too, just slower. The CUDA pins in `pyproject.toml` (`torch==2.9.1+cu128`, `torchvision==0.24.1+cu128`, from the cu128 index) are for Windows/Linux; on a CPU-only machine replace them with plain `torch` and `torchvision`.

## Implementation notes

- Nothing is seeded. Weight initialisation and DataLoader shuffling are random, so a fresh run gives slightly different numbers: the final run peaked at 0.8299, 0.8270 and 0.8387 across the three replays behind this repository. The numbers above and in the notebook come from the stored run.
- `keras-image-helper`, used in the prediction cell, only downloads the image and resizes it; its dependencies are numpy and pillow. No Keras or TensorFlow is installed.
- torch 2.9.1 defaults `torch.onnx.export` to the new dynamo exporter, which needs `onnxscript` and does not accept `dynamic_axes`; the notebook passes `dynamo=False` to use the legacy exporter, as in the workshop run.
- The workshop README's section 11 snippet builds the model with `size_inner=32`; the author's own notebook uses `size_inner=100`, which is what the trained checkpoint needs, so the notebook uses 100.
- `!wget` is replaced by `urllib` with a check for an existing file, since the notebook is run outside Colab.

## Credits

- Course and workshop: [DataTalksClub Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp), [PyTorch workshop](https://github.com/DataTalksClub/machine-learning-zoomcamp/tree/main/08-deep-learning/pytorch)
- Dataset: [clothing-dataset-small](https://github.com/alexeygrigorev/clothing-dataset-small) by Alexey Grigorev
