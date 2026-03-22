# BiFlow-SignViP: Generative Video Bi-Flow for Sign Language Production

A sophisticated experimental framework that replaces the Sign Video Diffusion Model in SignViP with the Generative Video Bi-flow approach (Liu & Ritschel, 2025).

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        BiFlow-SignViP Architecture                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────────┐  │
│  │  Text Input  │───▶│   Token      │───▶│  FSQ Decoder                 │  │
│  │              │    │  Translator  │    │  (Discrete → Continuous)     │  │
│  └──────────────┘    └──────────────┘    └──────────────────────────────┘  │
│                                                      │                      │
│                                                      ▼                      │
│  ┌──────────────┐    ┌──────────────────────────────────────────────────┐  │
│  │ Initial Frame│───▶│           Bi-Flow ODE Generator                  │  │
│  │ + Noise      │    │  ┌────────────────┐  ┌────────────────────────┐  │  │
│  └──────────────┘    │  │ Forward Flow   │  │   Denoising Flow       │  │  │
│                      │  │ (Frame→Frame)  │  │   (Error Correction)   │  │  │
│                      │  └────────────────┘  └────────────────────────┘  │  │
│                      │           │                      │               │  │
│                      │           ▼                      ▼               │  │
│                      │  ┌─────────────────────────────────────────────┐ │  │
│                      │  │  Joint ODE: α·v_flow + (1-α)·v_denoise      │ │  │
│                      │  └─────────────────────────────────────────────┘ │  │
│                      └──────────────────────────────────────────────────┘  │
│                                                      │                      │
│                                                      ▼                      │
│                      ┌──────────────────────────────────────────────────┐  │
│                      │              Generated Video Frames              │  │
│                      └──────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Key Components

### 1. Multi-Condition Encoder
- OpenPose for body pose extraction
- 3D hand representation (MANO-based)
- Facial landmark detection
- Temporal encoding

### 2. Bi-Flow ODE Model
- **Forward Flow**: Direct frame-to-frame mapping (no noise-to-frame denoising)
- **Denoising Flow**: Error correction via controlled noise injection
- **Joint ODE**: Weighted combination with interpolation parameter α

### 3. FSQ Autoencoder (from SignViP)
- Finite Scalar Quantization for discrete token representation
- Multi-condition embedding compression

### 4. Multi-Condition Token Translator (from SignViP)
- Text-to-token translation
- Maintains original SignViP architecture

## Training Stages

| Stage | Component | Objective |
|-------|-----------|-----------|
| Stage 1 | Bi-Flow Generator + Multi-Condition Encoder | Reconstruction + Temporal Consistency |
| Stage 2 | FSQ Autoencoder | Multi-condition embedding compression |
| Stage 3 | Token Translator | Text-to-discrete token mapping |

## Installation

```bash
# Clone repository
git clone <repo_url>
cd biflow-signvip

# Create conda environment
conda create -n biflow-signvip python=3.10
conda activate biflow-signvip

# Install dependencies
pip install -r requirements.txt

# Install OpenPose (follow official instructions)
# Install project in development mode
pip install -e .
```

## Quick Start

```bash
# Train Stage 1: Bi-Flow Generator
python scripts/train_stage1_biflow.py --config configs/stage1_biflow.yaml

# Train Stage 2: FSQ Autoencoder
python scripts/train_stage2_fsq.py --config configs/stage2_fsq.yaml

# Train Stage 3: Token Translator
python scripts/train_stage3_translator.py --config configs/stage3_translator.yaml

# Inference
python scripts/inference.py --text "Hello, how are you?" --output output.mp4

# Run full evaluation suite
python scripts/evaluate.py --config configs/evaluation.yaml
```

## Evaluation Suite

### Semantic Fidelity Metrics
- BLEU-1/2/3/4, ROUGE-L, METEOR (video-to-text back-translation)
- Pose-to-text back-translation metrics

### Video Quality Metrics
- FVD (Fréchet Video Distance)
- FID (Fréchet Inception Distance)
- LPIPS, PSNR, SSIM

### Temporal Coherence Metrics
- Optical flow consistency
- Pose temporal consistency
- Hand trajectory smoothness
- VMAF

### Efficiency Metrics
- Frames per second
- NFEs (Neural Function Evaluations)
- GPU memory consumption
- FLOPs per frame

## Ablation Studies

```bash
# ODE solver steps ablation
python scripts/ablation_ode_steps.py --steps 1,3,5,10,20,50

# Noise injection level ablation
python scripts/ablation_noise_level.py --epsilon 0.0,0.1,0.3,0.5,0.7,1.0

# ODE solver comparison
python scripts/ablation_ode_solvers.py --solvers euler,heun,rk4,adaptive
```

## Datasets Supported

- **RWTH-PHOENIX-Weather-2014T** (German Sign Language)
- **How2Sign** (American Sign Language)
- **CSL-Daily** (Chinese Sign Language)
- **AUTSL** (Multi-lingual)

## Citation

```bibtex
@article{biflow-signvip,
  title={Generative Video Bi-Flow for Sign Language Production},
  author={},
  year={2025}
}
```

## License

MIT License
