# Mod-CL: Modulation Consistency-based Contrastive Learning for Self-Supervised Automatic Modulation Classification

[中文说明](README_zh-CN.md)

This repository provides the official implementation of the paper:

**Modulation Consistency-based Contrastive Learning for Self-Supervised Automatic Modulation Classification**

📄 Paper: [IEEE TCOM: Modulation Consistency-based Contrastive Learning for Self-Supervised Automatic Modulation Classification](https://ieeexplore.ieee.org/document/11863576)

## Overview

Mod-CL is a self-supervised contrastive learning framework for automatic modulation classification (AMC).

The key idea is to exploit **intra-instance modulation consistency**: different temporal segments of the same signal instance may have different local waveform patterns, but they share the same modulation type.

Based on this observation, Mod-CL constructs positive pairs from different temporal segments of the same IQ signal and learns modulation-discriminative representations without requiring labels during pretraining.

## Framework

During self-supervised pretraining, each IQ signal is:

1. Augmented into two stochastic views;
2. Split into temporal segments;
3. Encoded by a shared encoder;
4. Optimized using a modulation-consistent contrastive loss.

The total loss consists of three parts:

- Segment Consistency Loss
- Augmentation Consistency Loss
- Joint Consistency Loss

After pretraining, the encoder is frozen and evaluated using linear probing for downstream modulation classification.

![Mod-CL framework](pipeline.png)

## Datasets

Experiments are conducted on public RadioML datasets:

- RadioML 2016.10A
- RadioML 2016.10B

Download the original datasets from [DeepSig](https://www.deepsig.ai/datasets/). The loader removes AM-SSB from 2016.10A, leaving 10 classes for both datasets.

```text
Mod-CL/
├── data/
│   ├── RML2016.10a_dict.pkl
│   └── RML2016.10b.dat
├── ModCL_pretrain.py
├── ModCL_linearprobe.py
├── models/
└── utils/
```

Both files must contain the standard pickled dictionary keyed by `(modulation, snr)` with arrays shaped `(N, 2, 128)`.

## Installation

The experiments use Python 3.8, PyTorch 2.0.1, and a single RTX 3090 (24 GB). A CUDA-capable GPU is required by these scripts.

```bash
conda create -n modcl python=3.8 -y
conda activate modcl
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
pip install "numpy<2" matplotlib tqdm
```

## Running the Code

### Self-supervised pretraining

```bash
python ModCL_pretrain.py --dataset data1 --epoch 240 --batchsize 256 --lr 0.001 --temperature 0.07 --gpu 0 --seed 42
```

### Few-shot linear probing

```bash
python ModCL_linearprobe.py --dataset data1 --epoch 80 --batchsize 256 --lr 0.001 --temperature 0.07 --shot 5 --gpu 0 --seed 42
```

Use `--dataset data2` in both commands for RadioML 2016.10B. `--shot` is the number of labeled samples per modulation class per SNR. `--seed` controls model randomness and few-shot sampling.

## Main Results

We evaluate Mod-CL on two public automatic modulation classification benchmarks, **RadioML 2016.10A** and **RadioML 2016.10B**.

### Linear Probing Results

Values show mean ± standard deviation over five random seeds.

#### RadioML 2016.10A

| Method | N=2 | N=5 | N=10 | N=20 | N=50 | N=100 |
|---|---:|---:|---:|---:|---:|---:|
| Random Init. | 13.59 ± 0.70 | 16.08 ± 0.56 | 16.95 ± 0.27 | 18.23 ± 0.21 | 20.13 ± 0.60 | 21.52 ± 0.71 |
| SimCLR | 45.52 ± 1.26 | 47.95 ± 1.03 | 49.07 ± 0.90 | 50.37 ± 0.57 | 51.68 ± 0.41 | 52.86 ± 0.36 |
| MoCo | 32.91 ± 2.81 | 38.60 ± 1.01 | 41.30 ± 1.62 | 42.83 ± 1.23 | 44.32 ± 1.55 | 45.56 ± 1.67 |
| SemiAMC | 36.32 ± 2.77 | 43.82 ± 0.45 | 47.51 ± 0.42 | 49.91 ± 0.53 | 53.90 ± 0.37 | 56.03 ± 0.11 |
| MAC | 27.92 ± 1.03 | 35.40 ± 0.91 | 41.65 ± 0.82 | 47.76 ± 0.75 | 54.53 ± 0.63 | 58.13 ± 0.69 |
| **Mod-CL** | **50.62 ± 2.66** | **57.10 ± 0.69** | **59.56 ± 0.30** | **60.50 ± 0.32** | **61.47 ± 0.17** | **61.95 ± 0.16** |

#### RadioML 2016.10B

| Method | N=2 | N=5 | N=10 | N=20 | N=50 | N=100 |
|---|---:|---:|---:|---:|---:|---:|
| Random Init. | 13.37 ± 1.39 | 15.88 ± 0.23 | 17.18 ± 0.20 | 18.26 ± 0.28 | 20.05 ± 0.47 | 21.51 ± 0.86 |
| SimCLR | 47.03 ± 1.17 | 49.16 ± 1.03 | 50.66 ± 0.39 | 51.89 ± 0.42 | 53.23 ± 0.48 | 54.34 ± 0.59 |
| MoCo | 38.07 ± 1.98 | 42.25 ± 0.68 | 43.44 ± 0.47 | 44.13 ± 0.44 | 45.44 ± 0.59 | 46.55 ± 0.55 |
| SemiAMC | 31.61 ± 3.13 | 39.99 ± 2.61 | 44.14 ± 1.45 | 48.24 ± 0.70 | 52.62 ± 0.06 | 55.52 ± 0.36 |
| MAC | 20.63 ± 0.93 | 26.92 ± 0.85 | 32.73 ± 0.72 | 38.82 ± 0.72 | 51.00 ± 0.76 | 57.51 ± 0.71 |
| **Mod-CL** | **50.70 ± 1.70** | **56.89 ± 1.56** | **59.68 ± 0.63** | **61.40 ± 0.54** | **62.72 ± 0.50** | **63.43 ± 0.47** |

These results show that Mod-CL is particularly effective in low-label regimes. For example, on RadioML 2016.10A, Mod-CL achieves **57.10%** accuracy with only `N=5` labeled samples, outperforming SimCLR by **9.15 percentage points**. On RadioML 2016.10B, Mod-CL achieves **56.89%** accuracy under the same label budget.

### Per-SNR Performance

The per-SNR results show that Mod-CL achieves the best overall trend on both datasets and maintains clear advantages in most SNR regions, especially under low-to-medium SNR conditions.

![Per-SNR linear probing accuracy](compare.png)

**Figure:** Curves are averaged over five seeds; shaded regions indicate one standard deviation. Per-SNR test accuracy under the linear probing protocol with `N=5` labeled samples per class per SNR on RadioML 2016.10A and RadioML 2016.10B.

## Acknowledgements

We thank the authors of the following works for making their code publicly available and providing essential references for our data augmentation and backbone design:

- Data augmentation: **AFLNet: Auxiliary Feature Learning-Guided Cross-Channel Automatic Modulation Classification** — [GitHub repository](https://github.com/HantongXING/AFLNet)
- Backbone: **SigDA: A Superimposed Domain Adaptation Framework for Automatic Modulation Classification** — [GitHub repository](https://github.com/HantongXING/SigDA)

## Citation

If you find this repository useful, please cite our paper:

Citation metadata is maintained in [`CITATION.cff`](CITATION.cff).

<!-- BEGIN AUTO-GENERATED CITATION -->
<!-- Generated from CITATION.cff; do not edit this block manually. -->
```bibtex
@article{wang2026modcl,
  title={Modulation Consistency-based Contrastive Learning for Self-Supervised Automatic Modulation Classification},
  author={Wang, Chenxu and Wang, Shuang and Han, Lirong and Hu, Xinyu and Mo, Hanlin and Xing, Hantong and Tegos, Sotiris A. and Jiao, Licheng},
  journal={arXiv preprint arXiv:2605.11875},
  year={2026},
  url={https://arxiv.org/abs/2605.11875}
}
```
<!-- END AUTO-GENERATED CITATION -->
