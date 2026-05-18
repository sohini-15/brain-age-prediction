# Brain Age Estimation

**Predict a person's age group from their brain MRI using multi-view deep learning.**

<br>

### 🔗 [Try the live demo →](https://brain-age-prediction-homm-git-main-sohini-15s-projects.vercel.app)

<br>

---

<br>

## What it does

Browse through real T1-weighted brain MRI scans from the OpenNeuro Pixar dataset. For each scan, the model extracts three orthogonal slices — axial, coronal, and sagittal — processes them through a shared ResNet encoder, and aggregates the features using DeepSets to predict whether the brain belongs to a child aged 3-5, a child aged 7-12, or an adult.

The key idea: a single 2D slice only captures structure from one anatomical plane. By treating the three views as an unordered set and learning a permutation-invariant representation, the model captures complementary structural information — cortical folding patterns, ventricular shape, and gray-white matter boundaries all present differently across views.

<br>

## Architecture

```
MRI Volume (.nii.gz)
    ├── Axial slice (Z middle)    ─┐
    ├── Coronal slice (Y middle)  ─┤── Shared ResMini Encoder (φ) ── 64-dim embeddings
    └── Sagittal slice (X middle) ─┘                                        │
                                                                            ▼
                                                                    Sum Pooling
                                                                   (DeepSets)
                                                                            │
                                                                            ▼
                                                                    MLP Classifier (ρ)
                                                                    64 → 32 → 3
                                                                            │
                                                                            ▼
                                                              [Ages 3-5 | Ages 7-12 | Adult]
```

**φ (per-element encoder):** ResMini — a 10-layer ResNet with 4 residual groups (8 → 16 → 32 → 64 channels), global average pooling, producing a 64-dimensional embedding per slice. Weights are shared across all three views.

**Aggregation:** Sum pooling over the set of 3 embeddings. This is the DeepSets formulation — any permutation of the input views produces the same output.

**ρ (set-level classifier):** MLP with one hidden layer (64 → 32 → 3) and dropout, outputting age group probabilities.

<br>

## Results

| Metric | Value |
|--------|-------|
| **Test accuracy** | 79.2% |
| **Ages 3-5 accuracy** | 70.0% |
| **Ages 7-12 accuracy** | 81.8% |
| **Adult accuracy** | 100.0% |
| **Parameters** | 177K |

Trained for 200 epochs with Adam (lr=0.0001, weight decay=1e-4) and ReduceLROnPlateau scheduling on 153 scans (70/15/15 split).

<br>

## The stack

| Layer | Tech |
|-------|------|
| **Model** | DeepSets + ResMini (custom 10-layer ResNet) |
| **Framework** | PyTorch |
| **Dataset** | OpenNeuro ds000228 — 153 T1-weighted MRI scans (Pixar study) |
| **Backend** | FastAPI, deployed on HuggingFace Spaces (Docker) |
| **Frontend** | Next.js, React, TypeScript |
| **Deployment** | Frontend on Vercel · Backend on HuggingFace Spaces |

<br>

## Project structure

```
brain-age-prediction/
│
├── frontend/                    ← Next.js app deployed on Vercel
│   ├── app/
│   │   └── page.tsx             ← MRI scan browser, predictions, confidence bars
│   └── package.json
│
├── data/                        ← MRI scans (not in repo — download from OpenNeuro)
│   ├── sub-pixar*_T1w.nii.gz
│   └── participants.tsv
│
├── output/                      ← Training outputs
│   ├── deepsets_resmini_best.pth
│   ├── metrics.json
│   └── demo_samples.json
│
├── train_deepsets.py            ← Training script (ResMini + DeepSets, multi-view)
└── README.md                    ← You are here
```

<br>

## Run training yourself

```bash
# 1. Download the dataset
pip install openneuro-py
python -m openneuro download --dataset ds000228 --target-dir data

# 2. Install dependencies
pip install torch torchvision nibabel pandas scipy pillow

# 3. Train (200 epochs, ~10-15 min on CPU)
python train_deepsets.py
```

The script pre-loads all 153 MRI volumes into memory, extracts three orthogonal slices per scan, trains the DeepSets + ResMini model, evaluates on a held-out test set, and saves the model checkpoint, training metrics, and demo samples with pre-computed predictions.

<br>

## Why DeepSets

Standard approaches to multi-view fusion either concatenate features (imposing an arbitrary view ordering) or use separate networks per view (tripling parameters). DeepSets provides permutation invariance by design: the model learns a shared encoder φ applied to each element of the set, then aggregates with a symmetric function (sum). This means the prediction is identical regardless of whether the input is {axial, coronal, sagittal} or {sagittal, axial, coronal}. It's the right inductive bias for anatomical views, which have no natural ordering.

<br>

---

Built by **Sohini** · MS Computer Engineering, Clemson University · BTech ECE, Heritage Institute of Technology