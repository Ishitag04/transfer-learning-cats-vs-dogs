# Transfer Learning on Cats vs Dogs (VGG16)

A hands-on comparison of four approaches to the classic cats-vs-dogs
classification problem — from a CNN trained from scratch to fine-tuned
transfer learning with VGG16 — to understand *why* and *how much*
transfer learning helps when data is limited.

## Results

| Approach | Train Acc | Val Acc | Key takeaway |
|---|---|---|---|
| Baseline CNN (dropout + batch norm) | 87% | 76% | Overfitting still visible |
| VGG16 Feature Extraction | 98% | 89% | Big jump, but wider train-val gap |
| Feature Extraction + Data Augmentation | 93% | 92% | Overfitting nearly eliminated |
| Fine-tuning (unfreezing block5) | 99% | 95% | Best result overall |

## What this project covers

1. **Baseline CNN** — a custom architecture trained from scratch,
   using dropout and batch normalization to control overfitting.
2. **Feature Extraction** — using VGG16 pretrained on ImageNet as a
   frozen feature extractor, with a custom dense classification head.
3. **Feature Extraction + Augmentation** — same as above, but with
   image augmentation (rotation, flips, zoom) applied during training
   to improve generalization.
4. **Fine-tuning** — unfreezing the last convolutional block (block5)
   of VGG16 and training it jointly with the dense head, using a
   low learning rate to avoid disrupting pretrained weights.

## Training curves

### 1. Baseline CNN
Accuracy 87% train / 76% val — a visible gap between train and validation
curves shows the model overfitting despite dropout and batch norm.

<img src="images/1_baseline_accuracy.png" width="420"> <img src="images/1_baseline_loss.png" width="420">

### 2. VGG16 Feature Extraction
Accuracy jumps to 98% train / 89% val — much stronger performance from
pretrained features, but the train-val gap widens.

<img src="images/2_feature_extraction_accuracy.png" width="420"> <img src="images/2_feature_extraction_loss.png" width="420">

### 3. Feature Extraction + Data Augmentation
93% train / 92% val — train accuracy is actually *lower* here, but the
train-val gap nearly disappears. This was the most interesting result:
augmentation traded a bit of memorization for real generalization.

<img src="images/3_augmentation_accuracy.png" width="420"> <img src="images/3_augmentation_loss.png" width="420">

### 4. Fine-tuning (block5 unfrozen)
99% train / 95% val — the best result overall, achieved by fine-tuning
only after the dense head was already well-trained.

<img src="images/4_finetuning_accuracy.png" width="420"> <img src="images/4_finetuning_loss.png" width="420">

## Key learning

Data augmentation had the biggest effect on *generalization*, not raw
accuracy — it closed the train-val gap almost completely (93%/92%)
even though feature extraction alone had a higher train accuracy.
Fine-tuning, applied last and after the dense head was already trained,
gave the best overall result (99%/95%).

## Dataset

[Cats vs Dogs](https://www.kaggle.com/datasets/salader/dogsvscats) dataset from Kaggle.

## Tech stack

TensorFlow / Keras, VGG16 (ImageNet weights), Google Colab (GPU runtime)

## Notebooks

- [`1_baseline_cnn.ipynb`](notebooks/1_baseline_cnn.ipynb)
- [`2_feature_extraction.ipynb`](notebooks/2_feature_extraction.ipynb)
- [`3_feature_extraction_with_augmentation.ipynb`](notebooks/3_feature_extraction_with_augmentation.ipynb)
- [`4_fine_tuning.ipynb`](notebooks/4_fine_tuning.ipynb)

## Setup

```bash
pip install -r requirements.txt
```

## Blog post

*(link here once live)*