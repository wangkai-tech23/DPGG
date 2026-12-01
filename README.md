# DPGG: Dual-Branch Part-Aware Graph Guided Framework for Sequential DeepFake Detection

**Jiawei Chu**

**Harbin** **Institute** **of** **Technology,** **Weihai**

⭐ If our code is helpful to you, please help star this repo. Thanks! 🤗

## 🆕 News

- **pretrained models**：[https://drive.google.com/drive/folders/1hWVx37L4HeifODWUy1S84LLbRbnhkgIW?usp=sharing](https://drive.google.com/drive/folders/1hWVx37L4HeifODWUy1S84LLbRbnhkgIW)
  - facial_attribute: Download the best_model_adaptive_attr.pt and best_model_adaptive_attr.pt models to the DDPG\results\swin_base\facial_attributes\pretrained\snapshots directory, and rename the two .pt files by **removing the “_attr” suffix**.
  - facial_component: Download the best_model_adaptive_comp.pt and best_model_adaptive_comp.pt models to the DDPG\results\swin_base\facial_components\pretrained\snapshots directory, and rename the two .pt files by **removing the “_comp” suffix**.

## **Overall Pipeline**

<img src="./figs/framework.png" width="95%" alt="DPGG Framework">

*Dual-branch architecture: Swin-Transformer visual branch + NPR artifact-aware graph branch, decoded by a Graph-Guided Multi-Source Cross-Attention (G-MSCA) decoder.*

------



## 🛠️ Installation

### 1) Requirements

- Python 3.9+ (recommended: 3.10)
- PyTorch 2.0+ with CUDA 11.8+
- NVIDIA GPU (VRAM ≥ 6 GB, 16+ GB recommended for training)

```bash
# Create environment
conda create -n dpgg python=3.10 -y
conda activate dpgg

# Install PyTorch (choose based on your CUDA version)
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install numpy pandas tqdm pillow tensorboard timm==0.4.12 matplotlib
```

### 2) Download Swin-Transformer Pretrained Weights

```bash
bash download_pretrained.sh          # Swin-Tiny backbone (~109 MB)
```

Verify installation:

```bash
python -c "
import torch; import torchvision; import timm
assert torch.cuda.is_available(), 'CUDA not available!'
print(f'PyTorch {torch.__version__} | GPU: {torch.cuda.get_device_name(0)}')
print('All dependencies ready.')
"
```

### 3) Download SegFace Pretrained Weights

Download `swinb_celeba_256.pt` from the following link:

https://drive.google.com/drive/folders/1hWVx37L4HeifODWUy1S84LLbRbnhkgIW?usp=sharing

Then place the downloaded file in:

```text
./pretrained/segface/swinb_celeba_256.pt
```

## 📂 Data Preparation

### 1）Download

The Seq-DeepFake dataset is available on HuggingFace:

- [rshaojimmy/Seq-DeepFake at main](https://huggingface.co/datasets/rshaojimmy/Seq-DeepFake/tree/main)

Expected directory structure:

```
data/
├── facial_components/
│   ├── annotations/
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
│   └── images/
│       ├── train/
│       ├── val/
│       └── test/
└── facial_attributes/
    ├── annotations/
    │   ├── train.csv
    │   ├── val.csv
    │   └── test.csv
    └── images/
        ├── train/
        ├── val/
        └── test/
```



### 2）Generate Part Masks (Required for Graph Branch)

The graph branch requires pre-computed 5-channel part masks from SegFace:

```bash
# For facial_components
python tools/generate_masks.py \
    --segface_root ./SegFace \
    --segface_ckpt pretrained/segface/swinb_celeba_256.pt \
    --segface_resolution 256 \
    --data_dir ./data \
    --dataset_name facial_components \
    --output_dir ./data/facial_components/masks

# For facial_attributes
python tools/generate_masks.py \
    --segface_root ./SegFace \
    --segface_ckpt pretrained/segface/swinb_celeba_256.pt \
    --segface_resolution 256 \
    --data_dir ./data \
    --dataset_name facial_attributes \
    --output_dir ./data/facial_attributes/masks
```

## 🚀 Usage

## Quick Start: Evaluation Using Pretrained Models

Change `log_name` in `test.sh` to `pretrained`.

```bash
LOGNAME='pretrained'                    # <-- CHANGE THIS
CONFIG='./configs/swin_base_graph.json' # or swin_base_graph_attr.json .
DATA_DIR='./data'
DATASET_NAME='facial_components'        # or facial_attributes.
TEST_TYPE='fixed'                        # fixed or adaptive. Depends on the pretrained model name.
RESULTS_DIR='./results'
```

run:

```bash
bash test.sh  # Edit LOGNAME and CONFIG inside first
```



## Training

```bash
# Train on facial_components
bash train.sh

# Train on facial_attributes
bash train_attr.sh
```

**Multi-GPU:** Edit `NUM_GPU` in the script (must match `CUDA_VISIBLE_DEVICES` count):

```bash
CUDA_VISIBLE_DEVICES=0,1 bash train.sh
```



## ⚠️ Notice

Due to the non-deterministic floating-point behavior of cuDNN convolution algorithms, evaluation results may vary slightly, typically within **0.5%**, across different hardware configurations, GPU models, or CUDA/cuDNN versions—even when using identical model weights and inputs.

**The model weights have not changed.** The results reported in the paper were obtained from our experiments and remain valid. The inference results reported in this repository were obtained on a dual-GPU server equipped with **2 × NVIDIA GeForce RTX 5090 GPUs (32 GB VRAM each)** and an **Intel Xeon Platinum 8470Q CPU**.

## 🙏 Acknowledgements

This project builds upon [SeqFakeFormer (ECCV 2022)](https://github.com/rshaojimmy/SeqDeepFake) by Rui Shao et al. We also thank the authors of [TSOM (WACV 2025)](https://github.com/lessons-ua/TSOM) for the strong baseline, [SegFace](https://github.com/deepinsight/insightface) for face parsing, and the NPR-DeepfakeDetection work for inspiring the artifact extraction design.
