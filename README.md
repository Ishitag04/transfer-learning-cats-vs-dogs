\# Transfer Learning on Cats vs Dogs (VGG16)



A hands-on comparison of four approaches to the classic cats-vs-dogs 

classification problem — from a CNN trained from scratch to fine-tuned 

transfer learning with VGG16 — to understand \*why\* and \*how much\* 

transfer learning helps when data is limited.



\## Results



| Approach | Train Acc | Val Acc | Key takeaway |

|---|---|---|---|

| Baseline CNN (dropout + batch norm) | 87% | 76% | Overfitting still visible |

| VGG16 Feature Extraction | 98% | 89% | Big jump, but wider train-val gap |

| Feature Extraction + Data Augmentation | 93% | 92% | Overfitting nearly eliminated |

| Fine-tuning (unfreezing block5) | 99% | 95% | Best result overall |



\## What this project covers



1\. \*\*Baseline CNN\*\* — a custom architecture trained from scratch, 

&#x20;  using dropout and batch normalization to control overfitting.

2\. \*\*Feature Extraction\*\* — using VGG16 pretrained on ImageNet as a 

&#x20;  frozen feature extractor, with a custom dense classification head.

3\. \*\*Feature Extraction + Augmentation\*\* — same as above, but with 

&#x20;  image augmentation (rotation, flips, zoom) applied during training 

&#x20;  to improve generalization.

4\. \*\*Fine-tuning\*\* — unfreezing the last convolutional block (block5) 

&#x20;  of VGG16 and training it jointly with the dense head, using a 

&#x20;  low learning rate to avoid disrupting pretrained weights.



\## Key learning



Data augmentation had the biggest effect on \*generalization\*, not raw 

accuracy — it closed the train-val gap almost completely (93%/92%) 

even though feature extraction alone had a higher train accuracy. 

Fine-tuning, applied last and after the dense head was already trained, 

gave the best overall result (99%/95%).



\## Dataset



\[Cats vs Dogs](https://www.kaggle.com/datasets/salader/dogsvscats) dataset from Kaggle.



\## Tech stack



TensorFlow / Keras, VGG16 (ImageNet weights), Google Colab (GPU runtime)



\## Notebooks



\- \[`1\_baseline\_cnn.ipynb`](notebooks/1\_baseline\_cnn.ipynb)

\- \[`2\_feature\_extraction.ipynb`](notebooks/2\_feature\_extraction.ipynb)

\- \[`3\_feature\_extraction\_with\_augmentation.ipynb`](notebooks/3\_feature\_extraction\_with\_augmentation.ipynb)

\- \[`4\_fine\_tuning.ipynb`](notebooks/4\_fine\_tuning.ipynb)



\## Blog post



\*link\*

