# Russian Sign Language Alphabet Recognition

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

A collaborative student project exploring real-time recognition of Russian manual alphabet gestures using hand landmarks and temporal classification. Developed by Anna and Anastasia.

## Approach

1. Extract 21 hand landmarks (63 coordinates per frame) with MediaPipe and OpenCV.
2. Fill missing detections, centre landmarks at the wrist, normalise hand size and resample to 32 frames.
3. Combine positions, hand-shape descriptors and temporal differences (190 features per frame in v4).
4. Train a two-layer bidirectional LSTM with temporal/geometric augmentation, validation-based checkpointing and early stopping.
5. Compare against Random Forest baselines using mean pose and movement summary features.
6. Run webcam inference with a confidence threshold and agreement across recent predictions.

## Dataset and evaluation

This project uses [Bukva: Russian Sign Language Alphabet Dataset](https://github.com/ai-forever/bukva) as its reported data source.

The original Bukva release documents 3,757 videos (3,097 training and 660 test videos). The local prepared dataset supplied with this student project contains 3,847 sequences across 34 classes (33 letters and a `no_event` class). These counts differ from the original release; the exact provenance of the additional samples and the local split has not yet been reconciled. The table below describes the local prepared dataset, not the official Bukva benchmark.

| Split | Sequences |
|---|---:|
| Training | 2,889 |
| Validation | 280 |
| Test | 678 |

The preprocessing script selects validation participants from the training partition and preserves the supplied test partition. The training script reports held-out accuracy and per-class accuracy; the baseline script reports equivalent test metrics. No independently verified accuracy is claimed here.

## Repository structure

| File | Purpose |
|---|---|
| `extract_hands.py` | Video-to-landmark extraction |
| `prepare_data.py` | Normalisation and dataset preparation |
| `train.py` | LSTM architecture, augmentation and training |
| `rf_check.py` | Random Forest comparisons |
| `diagnose.py` | Landmark quality and class similarity diagnostics |
| `camera.py` | Real-time webcam inference |

## Getting started

Suggested environment: Python 3.11. The dependency list is a proposed compatibility configuration for the legacy MediaPipe Hands API; a full clean-environment run has not yet been verified.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Download the data from the official [Bukva repository](https://github.com/ai-forever/bukva#downloads) and review its [specific license terms](https://github.com/ai-forever/bukva/blob/main/license/en_us.pdf) before use. To reproduce the local experimental dataset exactly, the corresponding local annotations and any additional samples are also required. Training requires labelled videos and a TSV annotation file with `attachment_id`, `text`, `user_id` and `train` columns. Run the commands from the repository root:

```bash
python extract_hands.py path/to/videos
python prepare_data.py path/to/annotations.tsv
python train.py
python rf_check.py
python diagnose.py path/to/annotations.tsv
```

To run the webcam demo, place a trusted, compatible `model_v4.pt` (or `model_v3.pt`) in the repository root:

```bash
python camera.py
```

Press Space to toggle mirrored input, or Q/Esc to exit. The current demo interface is in Russian.

## Limitations and future work

- This is an isolated-letter recognition prototype, not a full sign language translation system.
- Performance under different lighting, viewpoints and signing styles needs further evaluation.
- The current detector tracks one hand; missing detections and ambiguous gestures can affect predictions.
- Dataset files and trained weights are excluded pending confirmation of redistribution rights. The original annotation file is not included in the supplied archive.
- The diagnostic script aggregates all partitions for exploratory analysis; its findings should not be used to tune a model while claiming an untouched test set.

## Dataset attribution

Karina Kvanchiani, Petr Surovtsev, Alexander Nagaev, Elizaveta Petrova and Alexander Kapitanov (2024). *Bukva: Russian Sign Language Alphabet*. [arXiv:2410.08675](https://arxiv.org/abs/2410.08675).

The dataset authors describe their license as a variant of CC BY-SA 4.0; refer to the [actual license document](https://github.com/ai-forever/bukva/blob/main/license/en_us.pdf) for specific conditions. This repository does not redistribute the dataset or model weights and does not claim ownership of the original data.

## Authors

Anna and Anastasia — collaborative academic project. Individual contributions can be documented once confirmed by both authors.
