X-Learn AI

AI-Powered Fracture Detection and Interactive Learning Platform

Overview

X-Learn AI is an educational deep learning application designed to assist students in understanding fracture identification using X-ray images. The platform combines AI-based fracture detection with interactive quiz-based learning to create a more engaging and practical educational experience.

The system uses a Convolutional Neural Network (CNN) trained on labeled X-ray datasets to classify images into:
Fractured
Non-Fractured

Features:
1.Doubt Solver
Upload X-ray images
AI-based fracture classification
Real-time prediction
Educational support for fracture understanding

2.Quiz Mode
Interactive fracture identification quizzes
Difficulty levels:
Easy
Medium
Hard
Timer-based assessment
Score tracking system
Practice using real X-ray images

## Upload classification

Doubt Solver evaluates the original view, rotations of 20 degrees in each direction, and a horizontal reflection of each view. A split decision at the 50% fracture-score threshold is reported as inconclusive. The displayed range measures disagreement across these six views. Grad-CAM explains the original view.

## Experimental fracture localization

In Doubt Solver, upload an X-ray and select **Suspected fracture (experimental)**. The whole-image score and the segmentation overlay use independent models. The orange outline is an estimate. An empty overlay means no region passed the validation-selected threshold.

The segmentation checkpoint uses a frozen ImageNet MobileNetV2 encoder and a decoder trained on expert fracture polygons from FracAtlas v1. Nearby numeric scan IDs were assigned to the same split in blocks of 12, and exact duplicate model inputs were removed. Patient-level independence is unverified. Training used 515 positive and 488 negative images. The decision threshold was selected on 614 separate validation images.

On the 581-image test split, 30 of 62 fracture-positive images received an overlay. Of these, 26 overlapped an expert region. The mean Dice overlap across all 62 positive images was 0.20 on the 56 × 56 output grid. On 519 negative images the locator produced 66 false highlights. These are internal research results.

To reproduce, download the FracAtlas v1 archive and the Keras ImageNet MobileNetV2 0.5-width, 224-pixel, no-top weights. Run the following from the project directory with their local paths.

```powershell
python train_locator.py <archive.zip> <mobilenet_weights.h5>
python evaluate_locator.py <archive.zip>
python -m streamlit run app.py
```

Abedeen et al., *FracAtlas*, Scientific Data 10, 490 (2023). [Paper](https://doi.org/10.1038/s41597-023-02432-4) · [Dataset v1](https://doi.org/10.6084/m9.figshare.22363012.v1) · [Keras backbone weights](https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.5_224_no_top.h5)

## Evaluation results

Read [MODEL_EVALUATION.txt](MODEL_EVALUATION.txt) for classifier and localization statistics, confidence intervals, split details, and evaluation limits. Per-image classifier predictions and machine-readable metrics are in [evaluation_results](evaluation_results/).
