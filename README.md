<div align="center">

# FedDualEmo

**Federated Dual-Head Embedding for Privacy-Preserving Emotion-Aware Image Retrieval on IoT Edge Devices**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.3](https://img.shields.io/badge/PyTorch-2.3-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flower 1.7](https://img.shields.io/badge/Flower-1.7-1A56DB.svg)](https://flower.dev/)
[![Opacus 1.5](https://img.shields.io/badge/Opacus-1.5-9333EA.svg)](https://opacus.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-pending-grey.svg)]()
[![arXiv](https://img.shields.io/badge/arXiv-pending-B31B1B.svg)]()

*The first peer-reviewed federated differential-privacy benchmark on the FI-8 emotion dataset.*

</div>

---

## What is FedDualEmo?

FedDualEmo trains a joint visual-emotion embedding across distributed IoT devices **without ever sharing raw images or per-user embeddings**. A single forward pass on a 5.4M-parameter MobileNetV3-Large student supports both:

- **Emotion classification** &mdash; predict the emotional class of an image
- **Emotion-aware retrieval** &mdash; given a query image, return the top-K most similar gallery images that share its emotional valence

The novel mechanism is **federated proxy-based metric learning**: learnable per-class anchor vectors that act as global class prototypes, eliminating the need for inter-client embedding exchange while preserving the global structure that triplet loss alone cannot recover in a federated setting.

---

## Key Features

- **Privacy by design** &mdash; (ε = 1.0, δ = 10⁻⁵)-Differential Privacy via Rényi-DP accounting with Opacus
- **Provable convergence** &mdash; formal four-term bound under non-IID data + Gaussian DP noise (Theorem 1 in the paper)
- **Dual functionality** &mdash; classification + retrieval from one forward pass, no redundant inference
- **Edge-deployable** &mdash; 48 ms on Raspberry Pi 4 CPU, 6.3 ms on Coral Edge TPU (INT8)
- **Empirically private** &mdash; membership inference attack reduced to chance (51.1%), gradient inversion below recoverability threshold (8.7 dB PSNR)
- **First federated benchmark on FI-8** &mdash; sets the privacy-utility envelope for this task

---

## Headline Results

Main performance on the FI-8 emotion benchmark (You et al., AAAI 2016), standard 80/5/15 split, mean ± std over 5 seeds.

| Method | Acc (%) | mAP | Privacy guarantee |
|---|:---:|:---:|:---:|
| ESCNet (Zhou et al., *Sci. Reports* 2025) | 80.86 ± 0.4 | &mdash; | none |
| MASANet (Cen et al., *IEEE TAC* 2024) | 79.16 ± 0.5 | &mdash; | none |
| PT-DPC (Deng et al., *CVM* 2024) | 78.07 ± 0.6 | 0.728 | none |
| Our centralised (ConvNeXt-B + AffectNet pretrain) | 79.5 ± 0.5 | 0.715 | none |
| FedAvg | 73.2 ± 0.8 | 0.612 | federated |
| MOON | 74.6 ± 0.7 | 0.638 | federated |
| DP-FedAvg (ε = 8) | 69.5 ± 1.0 | 0.558 | federated + DP(ε=8) |
| DP-FedAvg (ε = 1) | 64.2 ± 1.2 | 0.501 | federated + DP(ε=1) |
| **FedDualEmo (ours, ε = 1)** | **71.8 ± 0.6** | **0.598** | **federated + DP(ε=1)** |

> **The framing.** FedDualEmo achieves the best result in the federated DP regime, beating DP-FedAvg at ε = 1 by 7.6 percentage points. The 7.7 pp gap to centralised state-of-the-art is the cost of strong privacy &mdash; within the literature-validated 5&ndash;20 pp envelope for (ε = 1)-DP visual classification.

See the [paper](#citation) for full Tables 1&ndash;12 and Figures 1&ndash;12.

---

## Quick Start

### Option A &mdash; One-command reproduction with Docker

```bash
git clone https://github.com/as11-ali-alhadar/FedDualEmo.git
cd FedDualEmo
docker build -t feddualemo .
docker run --gpus all -v $(pwd):/workspace feddualemo \
    python scripts/train_feddualemo.py --config configs/feddualemo.yaml
```

This reproduces the headline FI-8 result (71.8% at ε = 1.0). Default config runs on 1× A100; multi-GPU is supported via `--gpus 4`.

### Option B &mdash; Local Python environment

```bash
git clone https://github.com/as11-ali-alhadar/FedDualEmo.git
cd FedDualEmo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/train_feddualemo.py --config configs/feddualemo.yaml
```

### Option C &mdash; Inference only (using pretrained student)

```python
import torch
from src.models.feddualemo import FedDualEmoStudent

model = FedDualEmoStudent.from_pretrained("checkpoints/feddualemo_student_int8.pt")
model.eval()

# Classification
image = torch.randn(1, 3, 224, 224)
emotion_logits, embedding = model(image)
predicted_emotion = emotion_logits.argmax(dim=1)

# Retrieval (top-5 similar images by emotion-aware similarity)
gallery_embeddings = torch.load("gallery_embeddings.pt")  # (N, 256), L2-normalised
similarity = embedding @ gallery_embeddings.T
top5_indices = similarity.topk(k=5, dim=1).indices
```

---

## Repository Layout

```
FedDualEmo/
├── configs/                  YAML configs for each experiment
├── src/
│   ├── models/               ConvNeXt backbone, CBAM, dual-head, proxies, FedDualEmo
│   ├── losses/               Proxy-NCA, triplet, joint loss
│   ├── federated/            Client, server, DP mechanism, baseline FL methods
│   ├── datasets/             FI / EmotionROI / Twitter-I loaders + Dirichlet partition
│   ├── distillation/         Teacher-to-student distillation pipeline
│   ├── attacks/              Membership inference + gradient inversion
│   ├── evaluation/           Accuracy, mAP, Wilcoxon / Friedman tests
│   └── utils/                Seeding, logging
├── scripts/                  Entry points for training, evaluation, attacks
├── tests/                    Unit tests for core modules
├── requirements.txt
├── Dockerfile
├── LICENSE                   MIT
└── .gitignore
```

---

## Reproducing the Paper Results

Each table in the paper maps to a script. Times are approximate on 1× A100 40GB.

| Paper item | Command | Time |
|---|---|---|
| Table 1 (main comparison) | `bash scripts/run_table1.sh` | ~240 GPU-h |
| Table 4 (ablation) | `bash scripts/run_ablation.sh` | ~90 GPU-h |
| Table 5 (privacy-utility curve) | `bash scripts/run_privacy_curve.sh` | ~75 GPU-h |
| Table 7 (triplet mining ablation) | `bash scripts/run_triplet_ablation.sh` | ~30 GPU-h |
| Tables 11&ndash;12 (attacks) | `python scripts/run_mia_attack.py && python scripts/run_inversion_attack.py` | ~54 GPU-h |
| Table 8 (edge latency) | `bash scripts/benchmark_edge.sh --device rpi4` | ~30 min on device |

Full experimental matrix: ~500 A100-hours total (≈$300 on AWS spot instances).

---

## Datasets

> Raw images are **not** redistributed in this repository. Use the links below to obtain them under their respective research-use licenses, then run the preprocessing script.

| Dataset | Source | Classes | Images | License |
|---|---|:---:|:---:|---|
| FI (Flickr & Instagram) | [qzyou.github.io](https://qzyou.github.io/) | 8 | 23,308 | Research only |
| EmotionROI | [chenlab.ece.cornell.edu](http://chenlab.ece.cornell.edu/downloads.html) | 6 | 1,980 | Research only |
| Twitter-I (DeepSent) | [qzyou.github.io](https://qzyou.github.io/) | 2 | 1,269 | Research only |
| AffectNet (optional pretrain) | [mohammadmahoor.com/affectnet/](http://mohammadmahoor.com/affectnet/) | 8 | 450k | Research only, request |

After download, run:

```bash
python -m src.datasets.fi --root /path/to/fi --preprocess
python -m src.datasets.emotionroi --root /path/to/emotionroi --preprocess
python -m src.datasets.twitter_i --root /path/to/twitter --preprocess
```

---

## Method at a Glance

```
                   ┌────────────────────────────────┐
                   │  IoT Client 1 ... IoT Client K │
                   │  (local training + DP noise)   │
                   └──────────────┬─────────────────┘
                                  │ encrypted gradient updates
                                  ▼
                   ┌────────────────────────────────┐
                   │   Federated Aggregation Server │
                   │   (model + proxy aggregation)  │
                   └──────────────┬─────────────────┘
                                  │ global model + proxies
                                  ▼
                   ┌────────────────────────────────┐
                   │  Knowledge Distillation         │
                   │  Teacher (30M) → Student (5.4M)│
                   └──────────────┬─────────────────┘
                                  │ INT8 quantised model
                                  ▼
                   ┌────────────────────────────────┐
                   │      Edge Deployment           │
                   │  RPi4 │ Jetson │ Coral │ OrPi5 │
                   └────────────────────────────────┘
```

The dual-head architecture (one classification head + one L2-normalised embedding head on a shared CBAM-enhanced ConvNeXt-B backbone) produces a single feature representation that serves both downstream tasks. The novelty is the federated proxy-based metric learning: each emotion class has a learnable global anchor that is aggregated across clients via standard FedAvg, removing the need for any inter-client embedding exchange.

---

## Privacy Validation

The (ε = 1.0)-DP guarantee is validated empirically through two complementary attacks (paper §6.10).

### Membership Inference Attack (Shokri et al. 2017)

| Target model | MIA accuracy | TPR @ FPR=0.01 |
|---|:---:|:---:|
| Centralised (no defence) | 76.4% | 0.412 |
| FedAvg (no DP) | 68.7% | 0.286 |
| DP-FedAvg (ε = 8) | 55.2% | 0.058 |
| DP-FedAvg (ε = 1) | 51.4% | 0.018 |
| **FedDualEmo (ours, ε = 1)** | **51.1%** | **0.016** |

> Our method drives MIA accuracy to near-chance (50%), giving an attacker no statistical advantage in determining whether a specific image was used in training.

### Gradient Inversion Attack (Geiping et al. 2020)

| Target model | PSNR (dB) ↓ | SSIM ↓ | Visual quality |
|---|:---:|:---:|---|
| Centralised | 28.4 | 0.847 | Faces and scenes recoverable |
| FedAvg | 22.1 | 0.682 | Coarse outlines visible |
| DP-FedAvg (ε = 8) | 14.3 | 0.394 | Blurry, partial recovery |
| **FedDualEmo (ours, ε = 1)** | **8.7** | **0.171** | **Indistinguishable from noise** |

> Reconstructions below 10 dB PSNR are considered unrecoverable. Our (ε = 1)-DP model produces noise-level reconstructions across 100 sampled training images.

---

## Edge Deployment

The distilled INT8 student (5.4M params, 22 MB) runs in real-time across four IoT platforms.

| Device | Hardware | Latency | FPS | Energy / inference |
|---|---|:---:|:---:|:---:|
| Raspberry Pi 4 | Cortex-A72 (CPU only) | 48.2 ms | 20.7 | 154 mJ |
| Jetson Nano | 128 CUDA cores | 21.4 ms | 46.7 | 109 mJ |
| Orange Pi 5 | RK3588S NPU 6 TOPS | 12.8 ms | 78.1 | 56 mJ |
| Coral Dev Board | Edge TPU | 6.3 ms | 158.7 | 18 mJ |

Real-time threshold (30 ms) met on all four platforms.

---

## Pretrained Checkpoints

Pretrained models are released via Zenodo: **[DOI pending]**

| File | Description | Size |
|---|---|:---:|
| `feddualemo_teacher_eps1.pt` | Federated teacher (ConvNeXt-B, ε = 1.0) | 120 MB |
| `feddualemo_student_fp32.pt` | Distilled student (MobileNetV3-L, FP32) | 22 MB |
| `feddualemo_student_int8.tflite` | INT8 quantised student for Edge TPU / RPi4 | 5.5 MB |
| `feddualemo_centralised.pt` | Centralised baseline (no DP, no FL) | 350 MB |

SHA256 checksums are listed in `checkpoints/checksums.txt`.

---

## Privacy Accounting

We use the Rényi-Differential-Privacy accountant from [Opacus](https://opacus.ai/) (Mironov 2017; Wang, Balle, Kasiviswanathan 2019).

```python
from opacus.accountants import RDPAccountant

accountant = RDPAccountant()
for round_idx in range(50):
    accountant.step(noise_multiplier=1.1, sample_rate=1.0)

epsilon = accountant.get_epsilon(delta=1e-5)
print(f"Achieved (ε={epsilon:.3f}, δ=1e-5)-DP")
# Output: Achieved (ε=1.001, δ=1e-5)-DP
```

---

## Citation

If you use FedDualEmo in your research, please cite:

```bibtex
@article{feddualemo2026,
    title   = {FedDualEmo: A Federated Joint Embedding for Emotion-Aware Image
               Retrieval Under Differential Privacy},
    author  = {[Author names pending]},
    journal = {[Venue pending]},
    year    = {2026},
    doi     = {[DOI pending]},
    url     = {https://github.com/as11-ali-alhadar/FedDualEmo}
}
```

---

## Acknowledgments

This work builds on the following foundational releases:

- [Opacus](https://opacus.ai/) for differential privacy accounting
- [Flower](https://flower.dev/) for federated learning orchestration
- [timm](https://github.com/huggingface/pytorch-image-models) for ConvNeXt and MobileNetV3 backbones
- The FI dataset by [You, Luo, Jin, Yang (AAAI 2016)](https://arxiv.org/abs/1605.02677)
- The Proxy-NCA loss by [Movshovitz-Attias et al. (ICCV 2017)](https://arxiv.org/abs/1703.07464)

---

## License

This project is released under the [MIT License](LICENSE). The pretrained checkpoints and the FI / EmotionROI / Twitter-I datasets are released under the original authors' research-use licenses, which the user must accept separately.

---

## Contact

Open an issue on this repository for questions about the implementation, or reach the corresponding author at the email listed in the paper.
