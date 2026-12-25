# Real vs. AI-Generated Face Classification
### Comparing Kullback–Leibler Divergence and Binary Cross-Entropy Using ResNet-50 and EfficientNet-B0

This repository contains the experimental implementation for the study **“The Effect of Kullback-Leibler Divergence Loss on AI-Generated Image Detection.”** The experiments investigate the use of Kullback–Leibler Divergence (KLD) and Binary Cross-Entropy (BCE) loss functions for distinguishing real and AI-generated face images using two pretrained convolutional neural network architectures: ResNet-50 and EfficientNet-B0.

The experiments are implemented in **PyTorch** and organized in the Jupyter Notebook [`Eksperimen_fix.ipynb`](Eksperimen_fix.ipynb).

## Research Objectives

The project aims to:

- Evaluate real vs. AI-generated face classification using ResNet-50 and EfficientNet-B0.
- Compare model performance when trained with KLD and BCE loss functions.
- Examine the consistency of experimental results across multiple random seeds.
- Investigate the effects of batch size, gradient clipping, and soft targets.
- Use the exact McNemar test to assess whether the performance differences between KLD and BCE are statistically significant.

## Dataset

The experiments use the **140K Real and Fake Faces** dataset available on Kaggle:

- **Dataset:** [`xhlulu/140k-real-and-fake-faces`](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)
- **Real images:** Real face images (FFHQ).
- **Fake images:** AI-generated face images (StyleGAN).
- **Image format:** JPG/JPEG.

The notebook collects images from the dataset's `train`, `valid`, and `test` directories. It then performs stratified sampling of 10% of the available images and creates a fixed train-validation-test split.

### Label Mapping

| Class | Label |
|---|---:|
| Fake | 0 |
| Real | 1 |

### Dataset Split

| Subset | Proportion |
|---|---:|
| Training | 80% |
| Validation | 10% |
| Testing | 10% |

The split is stratified by class and saved as `data/data_split_80_10_10.csv` so that the same data partition can be reused across experiments.

> **Note:** The 10% sampling is performed before the 80:10:10 split. Therefore, the final experiment uses 10% of the images collected from the dataset folders, not the entire dataset.

## Methodology

### 1. Image Preprocessing

All images undergo the following preprocessing steps:

1. Convert images to RGB.
2. Resize images to **224 × 224** pixels.
3. Apply data augmentation to training images:
   - Random horizontal flip (probability = 0.5).
   - Color jitter:
     - Brightness = 0.1
     - Contrast = 0.2
     - Saturation = 0.2
4. Convert images to tensors.
5. Normalize using ImageNet mean and standard deviation.

ImageNet normalization parameters:

```python
mean = (0.485, 0.456, 0.406)
std  = (0.229, 0.224, 0.225)
```

Data augmentation is applied to the training subset only. Validation and test images are resized and normalized without augmentation.

### 2. Model Architectures

Two pretrained models from Torchvision are used:

- **ResNet-50** — pretrained using ImageNet weights.
- **EfficientNet-B0** — pretrained using ImageNet weights.

The final classification layer of each architecture is replaced with a fully connected layer containing **two output units**, corresponding to the fake and real classes.

### 3. Loss Functions

The primary comparison involves two loss functions:

**Kullback–Leibler Divergence (KLD)**

KLD is calculated using the log-softmax output and one-hot encoded target distributions.

**Binary Cross-Entropy (BCE)**

BCE is calculated using the softmax probabilities and one-hot encoded targets.

Both methods use two output logits and two-class one-hot targets in the main experiments.

> **Methodological note:** With two classes, softmax probabilities, and one-hot targets, categorical KLD and binary cross-entropy formulations can be mathematically equivalent under corresponding reductions. Consequently, the comparison should not automatically be interpreted as a comparison of fundamentally different optimization objectives.

## Experimental Configuration

The main experimental configuration is:

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Input image size | 224 × 224 |
| Batch size | 64 |
| Maximum epochs | 30 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Early stopping patience | 5 |
| Architectures | ResNet-50, EfficientNet-B0 |
| Loss functions | KLD, BCE |
| Random seeds | 42, 43, 44, 45, 46 |
| Pretrained weights | ImageNet |
| Device | CUDA if available; otherwise CPU |

The notebook sets random seeds for Python, NumPy, and PyTorch. It also configures deterministic cuDNN behavior to support reproducibility.

## Experiments

The notebook contains the following experimental stages.

### 1. Main KLD vs. BCE Experiments

Both architectures are trained using KLD and BCE loss functions for five random seeds:

- 42
- 43
- 44
- 45
- 46

This results in 20 main experiment runs:

`2 architectures × 2 loss functions × 5 seeds = 20 runs`

### 2. Multi-Seed Performance Analysis

The results from the five seeds are summarized using:

- Mean accuracy
- Mean precision
- Mean recall
- Mean F1-score
- Standard deviation for each metric

This analysis is used to examine the consistency of model performance across different random seeds.

### 3. Batch Size Experiments

The effect of batch size is investigated using:

- Batch size 16
- Batch size 32
- Batch size 64 (baseline)

The additional training runs use seed 42, both architectures, and both loss functions.

### 4. Gradient Clipping Experiments

The notebook compares training with and without gradient clipping:

- With gradient clipping: maximum norm = 0.1
- Without gradient clipping

The comparison uses seed 42, batch size 64, both architectures, and both loss functions.

### 5. Soft Target Experiments

Additional experiments investigate label smoothing with a smoothing factor of **0.05**.

The target distributions are:

| Actual Class | Soft Target |
|---|---|
| Fake (0) | `[0.95, 0.05]` |
| Real (1) | `[0.05, 0.95]` |

Separate experiments are conducted for:

- KLD with soft targets.
- BCE with soft targets.

The soft-target experiments use seed 42 and batch size 64.

### 6. McNemar Statistical Test

The exact two-sided McNemar test is used to compare KLD and BCE predictions for the same architecture, seed, and test samples.

The test uses paired prediction outcomes and a significance level of:

```python
alpha = 0.05
```

The analysis reports the discordant prediction pairs, p-value, and statistical conclusion. A statistically significant result is identified when `p-value < 0.05`.

## Evaluation Metrics

The models are evaluated on the test set using:

- **Accuracy:** Overall proportion of correctly classified images.
- **Precision:** Proportion of predicted fake images that are actually fake.
- **Recall:** Proportion of actual fake images correctly detected.
- **F1-score:** Harmonic mean of precision and recall.

For precision, recall, and F1-score, the notebook defines **fake (label 0)** as the positive class.

A confusion matrix is also generated using the class order:

```text
[fake, real]
```

## Repository Contents

```text
Eksperimen-TA/
│
├── Eksperimen_fix.ipynb
└── README.md
```

The notebook generates experiment artifacts in the configured Google Drive project directory. These include:

```text
KLD_BCE_Multiseed/
│
├── data/
│   └── data_split_80_10_10.csv
│
├── models/
├── histories/
├── predictions/
├── metrics/
├── checkpoints/
│
├── all_runs_metrics.csv
├── experiment_config.json
│
├── batch_size_16/
├── batch_size_32/
│
├── gradient_clipping_comparison/
│   ├── clip_0.1/
│   └── no_clip/
│
├── kld_soft_target_seed42/
└── bce_soft_target_seed42/
```

Additional result files, such as `mcnemar_kld_vs_bce.csv`, are generated by the corresponding analysis cells.

## Requirements

The notebook is designed to run in **Google Colab**.

Main libraries used:

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- SciPy
- Matplotlib
- Seaborn
- Pillow
- KaggleHub

The notebook installs KaggleHub with:

```python
!pip -q install kagglehub
```

Other dependencies are imported in the notebook's environment setup cell. Google Drive is used to store datasets, model checkpoints, and experiment results.

## How to Run

1. Open [`Eksperimen_fix.ipynb`](Eksperimen_fix.ipynb) in Google Colab.
2. Connect your Google account and mount Google Drive.
3. Update `PROJECT_DIR` in the first setup cell to the desired Google Drive directory.
4. Run the environment setup and dependency installation cells.
5. Download the dataset through KaggleHub.
6. Run the dataset sampling and split-generation cells.
7. Run the model configuration and preprocessing cells.
8. Execute the main experiments for seeds 42, 43, 44, 45, and 46.
9. Run the additional experiments as needed.
10. Run the result summary and statistical analysis cells after the corresponding experiment outputs have been generated.

### Execution Notes

- Run the notebook cells in their intended order because later experiments reuse variables and functions defined earlier.
- The notebook requires access to Google Drive for persistent experiment storage.
- A CUDA-enabled GPU is recommended to reduce training time. The notebook can also use CPU when CUDA is unavailable.
- The fixed split CSV is reused when its image paths remain valid. If the paths are no longer available, the notebook rebuilds the split deterministically from the downloaded dataset.
- Run the soft-target comparison cells only after the corresponding KLD and BCE soft-target experiments have completed.
- Run the batch-size and gradient-clipping analysis cells only after their respective training experiments have generated the required result files.
- Ensure that the main experiment metrics and prediction files exist before running the multi-seed summary and McNemar test.

## Reproducibility

The notebook supports reproducibility through:

- Fixed random seeds.
- Stratified sampling.
- A saved train-validation-test split.
- ImageNet pretrained weights.
- Consistent training and evaluation procedures.
- Saved model checkpoints, training histories, predictions, and metrics.

The experiment configuration is also exported to JSON files for reference.

## Acknowledgements

- Dataset: [140K Real and Fake Faces — Kaggle](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)
- Deep learning framework: [PyTorch](https://pytorch.org/)
- Model architectures and pretrained weights: [Torchvision](https://pytorch.org/vision/stable/models.html)
