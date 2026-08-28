# Siamese Neural Network for Image Similarity Learning

A practical implementation of a **Siamese Neural Network** using the **MNIST handwritten digit dataset** to study similarity learning, shared-weight feature extraction, contrastive loss, and embedding-space representations.

This project serves as a foundational experiment for understanding how Siamese Networks can be applied to image comparison tasks and potentially extended toward **rice disease severity estimation**.

---

## 📌 Project Overview

Traditional image classification networks learn to assign an image to a predefined class:

```text
Image → CNN → Class
```

A Siamese Network instead learns to determine whether **two inputs are similar or different**:

```text
                    ┌──→ Shared CNN ──→ Embedding A ──┐
Image A ────────────┤                                  │
                    │                                  ▼
                    │                            Distance
                    │                                  │
                    │                                  ▼
                    │                           Similar / Different
                    │                                  ▲
                    │                                  │
Image B ────────────┤                                  │
                    └──→ Shared CNN ──→ Embedding B ──┘
```

The two branches use the **same neural network and shared weights**.

The network learns an embedding space where:

* Similar images have **small embedding distances**
* Dissimilar images have **large embedding distances**

---

# 🎯 Objectives

The primary objectives of this project are:

1. Understand the architecture of a Siamese Neural Network.
2. Generate positive and negative image pairs.
3. Implement a shared CNN feature extractor.
4. Generate compact image embeddings.
5. Calculate similarity using Euclidean distance.
6. Train the network using contrastive loss.
7. Evaluate similarity prediction performance.
8. Analyze learned embedding representations.
9. Visualize the distance distributions of similar and dissimilar pairs.
10. Investigate the potential applicability of Siamese Networks to rice disease severity estimation.

---

# 📂 Dataset

## MNIST

The experiment uses the **MNIST handwritten digit dataset**.

| Property          |     Value |
| ----------------- | --------: |
| Training images   |    60,000 |
| Test images       |    10,000 |
| Number of classes |        10 |
| Image size        |   28 × 28 |
| Image type        | Grayscale |
| Pixel range       |     0–255 |

The images are normalized to the range:

```text
[0, 255] → [0, 1]
```

---

# 🔗 Pair Generation

Siamese Networks require pairs of inputs rather than individual samples.

Two types of pairs are generated.

## Positive Pair

Two images belonging to the same class.

```text
Image A = 7
Image B = 7

Label = 1
```

The network should learn to produce a **small distance**.

## Negative Pair

Two images belonging to different classes.

```text
Image A = 7
Image B = 3

Label = 0
```

The network should learn to produce a **large distance**.

Therefore:

```text
Label 1 → Same → Small Distance

Label 0 → Different → Large Distance
```

---

# 🧠 Model Architecture

The model consists of a shared CNN encoder followed by a distance calculation layer.

## Shared CNN Encoder

```text
Input: 28 × 28 × 1
        ↓
Conv2D (32 filters)
        ↓
MaxPooling
        ↓
Conv2D (64 filters)
        ↓
MaxPooling
        ↓
Flatten
        ↓
Dense (128)
        ↓
Dense (64)
        ↓
64-D Embedding
```

Each image is converted into a **64-dimensional feature vector**.

---

## Siamese Architecture

```text
                         ┌───────────────────┐
                         │   Shared CNN      │
                         │     Encoder       │
                         └─────────┬─────────┘
                                   │
                         ┌─────────┴─────────┐
                         │                   │
                     Embedding A         Embedding B
                         │                   │
                         └─────────┬─────────┘
                                   │
                                   ▼
                         Euclidean Distance
                                   │
                                   ▼
                         Similar / Different
```

### Important

The two CNN branches are **not independently trained networks**.

They share the exact same weights:

```text
Encoder(Image A)
        │
        ├── Same weights
        │
Encoder(Image B)
```

This shared representation allows the model to learn a consistent feature space.

---

# 📐 Similarity Measurement

The distance between two embeddings is calculated using Euclidean distance:

$$
D(A,B) =
\left\|f(A)-f(B)\right\|_2
$$

where:

* \(f(A)\) = embedding of image A
* \(f(B)\) = embedding of image B
* \(D(A,B)\) = distance between the embeddings

A smaller distance indicates greater similarity.

---

# 📉 Contrastive Loss

The network is trained using **contrastive loss**.

$$
L =
yD^2 +
(1-y)\max(0,m-D)^2
$$

where:

* \(y = 1\) for similar pairs
* \(y = 0\) for dissimilar pairs
* \(D\) is the Euclidean distance
* \(m\) is the margin

### For similar pairs

When:

```text
y = 1
```

the loss becomes:

$$
L = D^2
$$

Therefore, the network is encouraged to minimize the distance.

```text
Same pair
    ↓
Distance ↓
    ↓
Loss ↓
```

### For dissimilar pairs

When:

```text
y = 0
```

the loss becomes:

$$
L = \max(0,m-D)^2
$$

The network is encouraged to push dissimilar samples at least `m` distance apart.

```text
Different pair
       ↓
Distance ↑
       ↓
Distance ≥ margin
       ↓
Loss → 0
```

---

# ⚙️ Training Configuration

The current experiment uses:

| Parameter           |              Value |
| ------------------- | -----------------: |
| Framework           | TensorFlow / Keras |
| Optimizer           |               Adam |
| Learning Rate       |              0.001 |
| Loss                |   Contrastive Loss |
| Embedding Dimension |                 64 |
| Batch Size          |                128 |
| Epochs              |                 10 |
| Input Size          |        28 × 28 × 1 |
| Distance Metric     |          Euclidean |
| Random Seed         |                 42 |

These parameters can be modified for experimentation.

---

# 📊 Evaluation

The model is evaluated using several metrics.

### Classification Metrics

* Accuracy
* Precision
* Recall
* F1-score

### Ranking / Threshold-independent Metrics

* ROC-AUC
* PR-AUC

### Additional Analysis

* Confusion Matrix
* Same-pair distance distribution
* Different-pair distance distribution
* PCA embedding visualization
* Example pair predictions

---

# 📈 Expected Analysis

One of the most important analyses is the distribution of learned distances.

Ideally:

```text
Distance

Small                              Large
│-------------------------------------│
│                                     │
│  SAME PAIRS             DIFFERENT  │
│  ███████                 ███████    │
│ █████████               █████████   │
│██████████               ██████████  │
│                                     │
└─────────────────────────────────────┘
```

The objective is to obtain a meaningful separation between the distance distributions of:

```text
Same-class pairs
        vs
Different-class pairs
```

A clear separation indicates that the network has learned useful similarity representations.

---

# 🔬 Embedding Visualization

The 64-dimensional embeddings can be projected into two dimensions using **PCA**.

```text
Original Image
      ↓
Shared CNN Encoder
      ↓
64-D Embedding
      ↓
PCA
      ↓
2-D Visualization
```

The resulting visualization can be used to investigate whether samples belonging to different digit classes form distinct regions in the learned representation space.

---

# 🧪 Experimental Workflow

```text
                    MNIST Dataset
                          │
                          ▼
                   Image Preprocessing
                          │
                          ▼
                    Pair Generation
                     /           \
                    /             \
             Positive Pair     Negative Pair
                    \             /
                     \           /
                      ▼         ▼
                    Shared CNN Encoder
                          │
                    ┌─────┴─────┐
                    ▼           ▼
                Embedding A  Embedding B
                    │           │
                    └─────┬─────┘
                          ▼
                  Euclidean Distance
                          │
                          ▼
                   Contrastive Loss
                          │
                          ▼
                       Training
                          │
                          ▼
                     Evaluation
                          │
             ┌────────────┼────────────┐
             ▼            ▼            ▼
          Metrics     Distances     Embeddings
```

---

# 📁 Repository Structure

```text
siamese-mnist/
│
├── README.md
│
├── siamese_mnist.ipynb
│
├── results/
│   ├── models/
│   │   ├── siamese_model.keras
│   │   └── siamese_encoder.keras
│   │
│   ├── plots/
│   │   ├── sample_pairs.png
│   │   ├── training_loss.png
│   │   ├── confusion_matrix.png
│   │   ├── roc_curve.png
│   │   ├── distance_distribution.png
│   │   └── embedding_visualization.png
│   │
│   └── predictions/
│       └── example_predictions.png
│
└── report/
    └── siamese_network_report.pdf
```

The exact structure may evolve as the experiment develops.

---

# 🚀 Running the Project

## Option 1 — Google Colab

Open the notebook in Google Colab and execute the cells sequentially.

The notebook contains:

1. Dataset loading
2. Preprocessing
3. Pair generation
4. Pair visualization
5. Encoder construction
6. Siamese model construction
7. Contrastive loss
8. Model training
9. Evaluation
10. Visualization
11. Embedding analysis

---

## Option 2 — Local Environment

Install the required dependencies:

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn
```

Then launch Jupyter:

```bash
jupyter notebook
```

Open:

```text
siamese_mnist.ipynb
```

---

# 🧩 Key Concepts Demonstrated

This project demonstrates practical implementation of:

* Siamese Neural Networks
* Shared-weight architectures
* Metric learning
* Contrastive learning
* Contrastive loss
* CNN feature extraction
* Embedding representations
* Euclidean distance
* Similarity learning
* Threshold-based classification
* ROC-AUC
* PR-AUC
* PCA visualization

---

# 🌾 Connection to Rice Disease Severity Estimation

This experiment is also intended as a preliminary investigation into whether Siamese architectures could be useful in the ongoing **rice disease severity estimation research**.

A possible future architecture could be:

```text
Healthy Reference Leaf
          │
          ▼
   Shared CNN Encoder
          │
          ▼
   Healthy Embedding
          │
          │
          │ Distance
          │
          ▼
    Test Leaf Embedding
          ▲
          │
   Shared CNN Encoder
          ▲
          │
     Test Rice Leaf
```

The learned distance could potentially represent the degree of feature-space deviation from a healthy reference.

Conceptually:

```text
Healthy
   ↓
Mild
   ↓
Moderate
   ↓
Severe
```

could correspond to progressively increasing distance from an appropriate healthy/reference representation.

However, this MNIST experiment **does not establish that Siamese distance is equivalent to disease severity**.

To use a Siamese architecture for severity estimation, additional research would be required, including:

* Appropriate disease/severity labels
* Pair construction based on severity
* Ordinal or continuous supervision
* Severity-aware loss functions
* Calibration of embedding distance
* Validation against expert annotations

Therefore, this project should be considered a **proof-of-concept for similarity learning**, rather than a completed rice severity estimation system.

---

# ⚠️ Limitations

1. MNIST is significantly simpler than real-world agricultural imagery.
2. Images are grayscale and have a uniform background.
3. The experiment uses class identity to construct positive and negative pairs.
4. Pair similarity does not directly correspond to disease severity.
5. Euclidean distance is not inherently a calibrated severity percentage.
6. Threshold selection affects similarity classification.
7. The learned embedding may not generalize directly to rice leaf images.
8. Real agricultural deployment would introduce variations in lighting, background, orientation, occlusion, disease appearance, and image quality.

---

# 🔮 Future Work

Potential extensions include:

### 1. Hard Negative Mining

Instead of randomly selecting negative pairs, select visually similar but different-class samples.

### 2. Triplet Networks

Extend the framework to:

```text
Anchor
Positive
Negative
```

and optimize:

$$
D(A,P) + \alpha < D(A,N)
$$

### 3. Siamese Networks for Rice Leaves

Train the architecture using rice leaf images rather than MNIST.

### 4. Severity-Aware Pairing

Construct pairs according to severity levels:

```text
Healthy ↔ Healthy
Mild ↔ Mild
Moderate ↔ Moderate
Severe ↔ Severe
```

and investigate whether the embedding captures severity-related structure.

### 5. Ordinal Severity Learning

Explore whether embedding distances can preserve the natural ordering:

```text
Healthy < Mild < Moderate < Severe
```

### 6. Continuous Severity Estimation

Investigate whether learned embeddings can be combined with a regression head to estimate a continuous severity score.

---

# 📚 Learning Outcomes

After completing this project, the following concepts should be understood:

> **Siamese Network → Shared Encoder → Embeddings → Distance → Contrastive Loss → Similarity Learning**

The experiment provides a practical foundation for understanding metric-learning architectures and their potential application to image-based agricultural research.

---

# 👨‍💻 Author

**Mayank Sinharay**

B.Tech — Computer Science & Engineering
IIIT Kalyani

---

# 📌 Project Status

**Status:** 🟡 In Progress

Current stage:

* [x] MNIST dataset loading
* [x] Image preprocessing
* [x] Positive/negative pair generation
* [x] Pair visualization
* [ ] Siamese CNN implementation
* [ ] Contrastive-loss training
* [ ] Model evaluation
* [ ] Embedding visualization
* [ ] Experimental analysis
* [ ] Professor-ready technical report
* [ ] Rice disease severity extension

---

## ⭐ Purpose of This Repository

This repository documents the implementation and experimental study of Siamese Neural Networks as part of a broader investigation into **deep-learning-based rice disease severity estimation**.

The goal is not merely to implement a model, but to understand the underlying **representation-learning mechanism, experimental behavior, limitations, and research applicability** of Siamese architectures.
