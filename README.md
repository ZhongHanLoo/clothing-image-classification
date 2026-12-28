# Clothing Image Classification

A MobileNetV2 classifier got **317 of 372 test photos right (85.22%)** across ten clothing categories. It recognised 71 of 73 shoes, but only 13 of 26 shirts. Seven shirts were labelled `longsleeve` by the model.

[Open the executed notebook](notebook.ipynb) for the experiments, examples of those mistakes and the ONNX checks.

## When to stop training

In my [augmented training run](https://github.com/ZhongHanLoo/clothing-image-classification/blob/08b841f17d4360e8098b421ae3f9b94c5a667fcd/notebook.ipynb), the model got 286 of 341 validation photos right at epoch 13. By epoch 50 it got 19 fewer right, even as its training accuracy kept climbing.

![Training accuracy rose while validation accuracy fell from 83.87% to 78.30%](validation.png)

I added image augmentation and extended training at the same time, so I couldn't isolate the effect of augmentation. That run had no test score.

## How much classifier do I need?

The augmented training loop froze the weights but still let BatchNorm update its running statistics. For the classifier comparison, MobileNetV2 stayed in evaluation mode. That let me reuse the same features for every classifier, without random crops or flips.

| Classifier | Mean peak validation accuracy ± SD |
|---|---:|
| Linear layer | 85.92% ± 0.78 pp |
| 100 hidden units | 85.73% ± 0.74 pp |
| 1,000 hidden units | 84.75% ± 0.59 pp |
| 100 hidden units, 0.2 dropout | 86.51% ± 0.29 pp |

Each classifier trained for ten epochs with three seeds at a learning rate of 0.001. The dropout model beat the linear layer by two validation images on average, but lost on one seed. The spread describes these runs on one split, not uncertainty across new datasets.

For the test I kept the workshop's 100-unit head with 0.2 dropout and fixed seed 1 in advance. Its best checkpoint came at epoch 4 (294/341 validation). **The test score above belongs to the fixed-feature model**, not the augmented model.

## How to run

From the repository root, with Git, Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/alexeygrigorev/clothing-dataset-small.git
git -C clothing-dataset-small checkout 11961516512414bf9f6c150a832cfd21b54a6b54
```

The supplied folders contain 3,068 training, 341 validation and 372 test images. Leave them next to the notebook under `clothing-dataset-small/`.

**Windows with NVIDIA CUDA 12.8:** `uv sync --locked` uses the GPU pins. The saved notebook used CPU features (317/372 correct). With the same seeds and features extracted on an RTX 5060 Laptop GPU, the model got 314/372 right (84.41%). Both runs selected epoch 4.

**Linux CPU (tested on ARM64):** use a separate environment instead of the CUDA lock. Install both vision packages from the same CPU index.

```bash
uv venv --python 3.12 .venv
uv --no-config pip install --python .venv/bin/python torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
uv --no-config pip install --python .venv/bin/python numpy==2.5.5 pillow==12.1.0 matplotlib==3.11.2 onnx==1.24.0 onnxruntime==1.32.0 ipykernel nbconvert
```

Select `.venv` in VS Code, open `notebook.ipynb` and run all cells. The first run downloads ImageNet weights. It plots the saved training log, trains the classifiers on fixed features and writes `clothing-head.pth` and `clothing_classifier_mobilenet_v2.onnx`. Rerunning replaces these files and `validation.png`.

The export expects normalised RGB tensors shaped `[batch, 3, 224, 224]`. The notebook checks the graph and compares all ten output scores with PyTorch on batches of one and four photos. No service is deployed.

## Acknowledgements

I followed [DataTalksClub’s ML Zoomcamp PyTorch workshop](https://github.com/DataTalksClub/machine-learning-zoomcamp/tree/main/08-deep-learning/pytorch) using [Alexey Grigorev’s clothing dataset](https://github.com/alexeygrigorev/clothing-dataset-small).
