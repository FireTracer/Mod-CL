# Mod-CL：用于自监督自动调制识别的调制一致性对比学习

[English](README.md)

本仓库提供以下论文的官方实现：

**Modulation Consistency-based Contrastive Learning for Self-Supervised Automatic Modulation Classification**

论文：[arXiv:2605.11875](https://arxiv.org/abs/2605.11875)

## 概述

Mod-CL 是一种面向自动调制识别（AMC）的自监督对比学习框架。

其核心思想是利用**实例内调制一致性**：同一信号实例的不同时间片段可能具有不同的局部波形，但共享相同的调制类型。

基于这一特性，Mod-CL 从同一 IQ 信号的不同时间片段构造正样本对，在预训练阶段无需标签即可学习具有调制判别能力的表征。

## 方法框架

在自监督预训练阶段，每条 IQ 信号依次经过：

1. 数据增强，得到两个随机视图；
2. 时间片段划分；
3. 共享编码器特征提取；
4. 调制一致性对比损失优化。

总损失包含三个部分：

- 片段一致性损失（Segment Consistency Loss）
- 增强一致性损失（Augmentation Consistency Loss）
- 联合一致性损失（Joint Consistency Loss）

预训练完成后，冻结编码器，通过线性探针评估其在下游调制识别任务中的表现。

![Mod-CL 方法框架](pipeline.png)

## 数据集

实验采用以下公开 RadioML 数据集：

- RadioML 2016.10A
- RadioML 2016.10B

可从 [DeepSig](https://www.deepsig.ai/datasets/) 下载原始数据集。加载器会移除 2016.10A 中的 AM-SSB 类别，因此两个数据集均使用 10 个调制类别。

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

两个数据文件均应为标准的 pickle 字典，以 `(modulation, snr)` 为键，对应数组的形状为 `(N, 2, 128)`。

## 环境安装

实验使用 Python 3.8、PyTorch 2.0.1，以及单张 RTX 3090 显卡（24 GB 显存）。运行脚本需要支持 CUDA 的 GPU。

```bash
conda create -n modcl python=3.8 -y
conda activate modcl
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
pip install "numpy<2" matplotlib tqdm
```

## 运行方法

### 自监督预训练

```bash
python ModCL_pretrain.py --dataset data1 --epoch 240 --batchsize 256 --lr 0.001 --temperature 0.07 --gpu 0 --seed 42
```

### 少样本线性探针

```bash
python ModCL_linearprobe.py --dataset data1 --epoch 80 --batchsize 256 --lr 0.001 --temperature 0.07 --shot 5 --gpu 0 --seed 42
```

若使用 RadioML 2016.10B，将两条命令中的数据集参数均改为 `--dataset data2`。`--shot` 表示每个调制类别、每个 SNR 下的标注样本数。`--seed` 控制模型随机性和少样本抽样。

## 主要结果

我们在两个公开的自动调制识别基准数据集 **RadioML 2016.10A** 和 **RadioML 2016.10B** 上评估 Mod-CL。

### 线性探针结果

结果为五个随机种子下的均值 ± 标准差。

#### RadioML 2016.10A

| 方法 | N=2 | N=5 | N=10 | N=20 | N=50 | N=100 |
|---|---:|---:|---:|---:|---:|---:|
| Random Init. | 13.59 ± 0.70 | 16.08 ± 0.56 | 16.95 ± 0.27 | 18.23 ± 0.21 | 20.13 ± 0.60 | 21.52 ± 0.71 |
| SimCLR | 45.52 ± 1.26 | 47.95 ± 1.03 | 49.07 ± 0.90 | 50.37 ± 0.57 | 51.68 ± 0.41 | 52.86 ± 0.36 |
| MoCo | 32.91 ± 2.81 | 38.60 ± 1.01 | 41.30 ± 1.62 | 42.83 ± 1.23 | 44.32 ± 1.55 | 45.56 ± 1.67 |
| SemiAMC | 36.32 ± 2.77 | 43.82 ± 0.45 | 47.51 ± 0.42 | 49.91 ± 0.53 | 53.90 ± 0.37 | 56.03 ± 0.11 |
| MAC | 27.92 ± 1.03 | 35.40 ± 0.91 | 41.65 ± 0.82 | 47.76 ± 0.75 | 54.53 ± 0.63 | 58.13 ± 0.69 |
| **Mod-CL** | **50.62 ± 2.66** | **57.10 ± 0.69** | **59.56 ± 0.30** | **60.50 ± 0.32** | **61.47 ± 0.17** | **61.95 ± 0.16** |

#### RadioML 2016.10B

| 方法 | N=2 | N=5 | N=10 | N=20 | N=50 | N=100 |
|---|---:|---:|---:|---:|---:|---:|
| Random Init. | 13.37 ± 1.39 | 15.88 ± 0.23 | 17.18 ± 0.20 | 18.26 ± 0.28 | 20.05 ± 0.47 | 21.51 ± 0.86 |
| SimCLR | 47.03 ± 1.17 | 49.16 ± 1.03 | 50.66 ± 0.39 | 51.89 ± 0.42 | 53.23 ± 0.48 | 54.34 ± 0.59 |
| MoCo | 38.07 ± 1.98 | 42.25 ± 0.68 | 43.44 ± 0.47 | 44.13 ± 0.44 | 45.44 ± 0.59 | 46.55 ± 0.55 |
| SemiAMC | 31.61 ± 3.13 | 39.99 ± 2.61 | 44.14 ± 1.45 | 48.24 ± 0.70 | 52.62 ± 0.06 | 55.52 ± 0.36 |
| MAC | 20.63 ± 0.93 | 26.92 ± 0.85 | 32.73 ± 0.72 | 38.82 ± 0.72 | 51.00 ± 0.76 | 57.51 ± 0.71 |
| **Mod-CL** | **50.70 ± 1.70** | **56.89 ± 1.56** | **59.68 ± 0.63** | **61.40 ± 0.54** | **62.72 ± 0.50** | **63.43 ± 0.47** |

这些结果表明，Mod-CL 在标注样本较少时尤为有效。例如，在 RadioML 2016.10A 上，仅使用 `N=5` 个标注样本时，Mod-CL 即达到 **57.10%** 的准确率，比 SimCLR 高 **9.15 个百分点**。在相同标注预算下，Mod-CL 在 RadioML 2016.10B 上达到 **56.89%** 的准确率。

### 不同 SNR 下的性能

Mod-CL 在两个数据集上的整体性能趋势最佳，并在大多数 SNR 区间保持明显优势，尤其是在低至中等 SNR 条件下。

![不同 SNR 下的线性探针准确率](compare.png)

**图：** RadioML 2016.10A 和 RadioML 2016.10B 上，每个类别、每个 SNR 使用 `N=5` 个标注样本时的各 SNR 测试准确率。曲线为五个随机种子的平均结果，阴影表示一个标准差。

## 致谢

感谢以下工作的作者公开代码，为我们的数据增强和 backbone 设计提供了必要参考：

- 数据增强：**AFLNet: Auxiliary Feature Learning-Guided Cross-Channel Automatic Modulation Classification** — [GitHub 仓库](https://github.com/HantongXING/AFLNet)
- Backbone：**SigDA: A Superimposed Domain Adaptation Framework for Automatic Modulation Classification** — [GitHub 仓库](https://github.com/HantongXING/SigDA)

## 引用

如果本仓库对您的研究有所帮助，请引用我们的论文：

引用信息统一维护于 [`CITATION.cff`](CITATION.cff)。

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
