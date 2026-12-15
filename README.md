# Semantic Segmentation: SegFormer vs DeepLabV3+

<p align="center">
  <b>Semantic Segmentation with Deep Learning and Automated Loss Optimization</b>
  <br>
  A comparative study of Transformer-based and CNN-based architectures for road-scene understanding.
</p>

<p align="center">
  <img src="SidhantNirupam_2401CS20_CS3103_Poster.webp" alt="Semantic Segmentation Project Poster" width="100%">
</p>

<p align="center">
  <b>Sidhant Nirupam</b>
  <br>
  B.Tech, Computer Science and Engineering
  <br>
  Indian Institute of Technology Patna
  <br>
  Roll No.: 2401CS20
</p>

---

## 📌 Project Overview

Semantic Segmentation is a computer vision task that assigns a semantic class label to every pixel in an image. Unlike image classification and object detection, semantic segmentation provides pixel-level understanding of a scene.

This project presents a comparative study of three approaches for road-scene semantic segmentation using a BDD100K-based dataset:

- **Random Forest:** Traditional machine learning baseline using handcrafted features.
- **SegFormer-B3:** Transformer-based architecture with a hierarchical MiT-B3 encoder.
- **DeepLabV3+:** CNN-based architecture using a ResNet-101 encoder and Atrous Spatial Pyramid Pooling (ASPP).

The project investigates the impact of different loss functions, composite loss formulation, and automated loss-weight optimization using Optuna's Tree-structured Parzen Estimator (TPE).

The final models are evaluated using multiple segmentation metrics across three random seeds.

## 🎯 Objectives

- Implement a traditional Random Forest baseline for semantic segmentation.
- Compare SegFormer-B3 and DeepLabV3+ architectures.
- Evaluate six different loss functions under class imbalance.
- Design a composite loss function combining multiple loss objectives.
- Explore automated loss-weight optimization using Optuna TPE.
- Investigate Exponential Moving Average (EMA) and Test-Time Augmentation (TTA).
- Evaluate model performance using multiple metrics and confusion matrices.
- Compare segmentation accuracy, computational complexity, and inference latency.

## 📂 Dataset

The project uses a BDD100K-based road-scene semantic segmentation dataset containing 19 semantic classes.

| Dataset Split | Number of Images |
|---|---:|
| Training | 3,200 |
| Validation | 800 |
| Testing | 1,000 |
| Total | 5,000 |

**Input image resolution:** 256 × 512 pixels

**Semantic classes:**

Road, Sidewalk, Building, Wall, Fence, Pole, Traffic Light, Traffic Sign, Vegetation, Terrain, Sky, Person, Rider, Car, Truck, Bus, Train, Motorcycle and Bicycle.

**Dataset links:**
- [BDD100K Dataset – Kaggle](https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k/data)
- [Google Drive Dataset](https://drive.google.com/file/d/1Df3gp28a1fsYJw0A8LrSTSR0Uts_k_Qs/view?usp=sharing)

### Data Preprocessing and Augmentation

The following preprocessing techniques are applied:

- RGB image conversion.
- Resizing to 256 × 512.
- ImageNet mean and standard deviation normalization.
- Random scaling between 0.75 and 1.25.
- Random cropping and horizontal flipping.
- Brightness and contrast adjustments.
- Bilinear interpolation for images and nearest-neighbour interpolation for segmentation masks.

Class imbalance is examined through training-set pixel distribution analysis.

## 🏗️ Model Architectures

### 1. Random Forest

A traditional machine learning baseline is implemented using handcrafted pixel-level features, including:

- Colour features.
- Texture features.
- Gradient features.
- Spatial features.

The model is trained using sampled training images and evaluated on the validation set.

### 2. SegFormer-B3

SegFormer-B3 is a Transformer-based semantic segmentation architecture.

Its main components include:

- Hierarchical MiT-B3 Transformer encoder.
- Multi-scale feature extraction.
- Lightweight MLP decoder.
- Pixel-level segmentation prediction.

### 3. DeepLabV3+

DeepLabV3+ is a CNN-based semantic segmentation architecture.

Its main components include:

- ResNet-101 encoder.
- Atrous Spatial Pyramid Pooling (ASPP).
- Multi-scale contextual feature extraction.
- Decoder for feature fusion and boundary refinement.

## 🧪 Loss Function Experiments

Six loss functions are evaluated to understand their impact on segmentation performance.

1. Cross-Entropy Loss (CE)
2. Weighted Cross-Entropy Loss
3. Dice Loss
4. Focal Loss
5. Tversky Loss
6. Lovasz-Softmax Loss

### Individual Loss Ablation Results

Validation mIoU (%):

| Loss Function | SegFormer-B3 | DeepLabV3+ |
|---|---:|---:|
| Cross-Entropy | 39.16 | 26.97 |
| Weighted CE | **42.25** | **30.18** |
| Dice | 41.25 | 28.90 |
| Focal | 39.48 | 28.56 |
| Tversky | 41.08 | 29.20 |
| Lovasz-Softmax | 37.51 | 26.49 |

Weighted Cross-Entropy achieves the highest validation mIoU for both architectures in this individual loss comparison.

### Composite Loss Function

A composite loss is constructed by combining multiple loss objectives:

\[
L = \lambda_{CE}L_{CE}
+\lambda_D L_{Dice}
+\lambda_F L_{Focal}
+\lambda_L L_{Lovasz}
\]

The objective is to balance different aspects of pixel-level classification and improve segmentation performance.

### Automated Loss Optimization using Optuna

Optuna with the Tree-structured Parzen Estimator (TPE) sampler is used to search for suitable composite-loss weights.

- Number of trials: 10
- Training subset: 600 images
- Validation subset: 200 images
- Objective: Maximize validation mIoU.

The best trial achieved 33.23% validation-subset mIoU.

An important experimental observation is that the Optuna-selected weights did not improve the average validation performance across both models compared with default weights. Therefore, default weights were retained for final evaluation.

### Additional Experiments

- Exponential Moving Average (EMA).
- Horizontal-flip Test-Time Augmentation.
- Multi-scale plus horizontal-flip Test-Time Augmentation.

Multi-scale-plus-flip TTA achieved the best validation configuration for both deep learning models.

## 📊 Final Test Results

Final evaluation is performed on the held-out test set using three random seeds: 42, 43 and 44.

Results are reported as mean ± standard deviation.

| Metric | SegFormer-B3 | DeepLabV3+ |
|---|---:|---:|
| mIoU (%) | **52.88 ± 0.22** | 42.79 ± 0.50 |
| Mean Dice (%) | **65.53 ± 0.24** | 52.65 ± 0.85 |
| Precision (%) | **69.73 ± 0.31** | 57.15 ± 0.94 |
| Recall (%) | **62.67 ± 0.27** | 50.94 ± 0.62 |
| Pixel Accuracy (%) | **90.52 ± 0.01** | 89.23 ± 0.04 |
| Boundary F1 (%) | **75.66 ± 0.15** | 67.84 ± 0.27 |

**Key observation:** SegFormer-B3 achieves a 10.09 percentage-point improvement in test mIoU over DeepLabV3+.

### Computational Complexity and Inference

| Metric | SegFormer-B3 | DeepLabV3+ |
|---|---:|---:|
| Total Parameters (M) | 47.237 | 45.674 |
| Trainable Parameters (M) | 47.237 | 45.674 |
| GFLOPs | 74.362 | 56.032 |
| Inference Time (ms/image) | 39.892 | 19.415 |

DeepLabV3+ offers lower computational cost and inference latency, while SegFormer-B3 provides higher segmentation accuracy.

## 🖼️ Visual Results

The project includes:

- Input road-scene images.
- Predicted semantic segmentation masks.
- Training-set class-pixel distribution.
- SegFormer-B3 architecture.
- DeepLabV3+ architecture.
- Normalized confusion matrices for both models.
- Individual loss-function comparison charts.

The confusion matrices indicate common classification errors involving visually similar classes, particularly building and vegetation, as well as road and sidewalk.

## ⚙️ Experimental Setup

| Configuration | Value |
|---|---|
| Framework | PyTorch |
| Environment | Google Colab |
| Input Resolution | 256 × 512 |
| Batch Size | 8 |
| Optimizer | AdamW |
| Learning Rate | 0.0001 |
| Weight Decay | 0.01 |
| LR Scheduler | Polynomial (Power 0.9) |
| Mixed Precision | Automatic Mixed Precision |
| Final Evaluation Epochs | 4 |
| Random Seeds | 42, 43, 44 |

Experiments are performed using the GPU available in Google Colab. Selected ablation and optimization experiments use smaller data subsets to manage computational requirements.

## 📈 Evaluation Metrics

The models are evaluated using:

- **Intersection over Union (IoU):** Measures overlap between predicted and ground-truth regions.
- **Mean Intersection over Union (mIoU):** Average IoU across all semantic classes.
- **Dice Score:** Measures overlap between predicted and ground-truth masks.
- **Precision:** Measures the correctness of positive pixel predictions.
- **Recall:** Measures the proportion of ground-truth pixels correctly identified.
- **Pixel Accuracy:** Measures the percentage of correctly classified valid pixels.
- **Boundary F1:** Evaluates segmentation boundary quality.

Pixels with ignore label 255 are excluded from metric calculations.

## 🏁 Conclusion

The experiments demonstrate that SegFormer-B3 outperforms DeepLabV3+ in all reported final test metrics on the BDD100K-based dataset.

SegFormer-B3 achieves 52.88% mIoU and 90.52% pixel accuracy, making it the better-performing architecture in terms of segmentation accuracy.

DeepLabV3+, on the other hand, offers faster inference with lower computational requirements.

The project also demonstrates the importance of loss-function selection, class imbalance handling, and inference-time augmentation in semantic segmentation.

## 🔮 Future Scope

- Train models for more epochs.
- Explore larger Optuna hyperparameter searches.
- Investigate class-balanced sampling strategies.
- Experiment with lightweight segmentation architectures.
- Apply model compression and optimization.
- Explore boundary-aware loss functions.
- Investigate higher input resolutions for small-object segmentation.

## 📚 Project Resources

All project materials are available below.

| Resource | Description |
|---|---|
| [Project Report (PDF)](SidhantNirupam_2401CS20_CS3103_Report%284%29.pdf) | Detailed 15-page technical report |
| [Project Poster (PowerPoint)](SidhantNirupam_2401CS20_CS3103_Poster.pptx) | Project summary and visual presentation |
| [Poster Preview (Image)](SidhantNirupam_2401CS20_CS3103_Poster.webp) | Quick visual overview |
| [Implementation Notebook](SidhantNirupam_2401CS20_CS3103_notebook%282%29.ipynb) | Complete experimental implementation |
| [Google Colab Notebook](https://colab.research.google.com/drive/1hW5SeFVx6KNomVcVmOHducztHsUkVW3M?usp=sharing) | Run the project in Google Colab |

## 👨‍💻 Author

**Sidhant Nirupam**

B.Tech – Computer Science and Engineering  
Indian Institute of Technology Patna

- GitHub: [@sidhant0802](https://github.com/sidhant0802)
- Email: sidhant_2401cs20@iitp.ac.in

---

<p align="center">
  <b>Semantic Segmentation with Deep Learning and Automated Loss Optimization</b>
  <br>
  Indian Institute of Technology Patna
</p>
