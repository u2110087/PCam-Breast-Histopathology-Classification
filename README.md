# Breast Histopathology Classification
Research demonstration only; not for clinical diagnosis.

## Dataset
[PatchCamelyon](https://huggingface.co/datasets/1aurent/PatchCamelyon). Check dataset terms before redistribution. Official partitions were used with limits of 10,000 training, 2,000 validation and 2,000 test patches.

## Run the application
Use Python 3.11 or another TensorFlow-compatible version.
```bash
pip install -r requirements.txt
python app.py
```
First obtain the original Stage 2 checkpoint from the project author and place ResNet50.weights.h5 in models/. Open the local URL printed by Gradio. Upload an RGB histopathology patch; the app resizes it to 96 × 96, predicts both class probabilities and overlays Grad-CAM for the predicted class.

## Experiments
Custom CNN, ResNet50 and EfficientNetB0 were compared. ResNet50 was selected for its F1 and ROC-AUC; EfficientNetB0 had higher recall. See results/model_comparison.csv for actual metrics.

```bash
python train.py
python evaluate.py
```
These scripts are extracted from the Stage 2 notebook's final training and evaluation cells. They use the original builders dictionary (ResNet preprocessing: subtract 127.5 then reverse RGB channels). They have not been independently executed outside Colab. Training downloads ImageNet initialization and streams PCam. The original notebooks are included.

## Explainability
See gradcam/xai_cases.json and the four image pairs. Grad-CAM is a model attribution, not a validated tumor segmentation. Two false negatives illustrate limitations.

## Status
The Gradio notebook was demonstrated in Colab. Standalone scripts require local verification. Final report, paper and slides are pending. Checkpoint access must be arranged with the author.
