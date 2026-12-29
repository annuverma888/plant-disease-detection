# Plant Disease Detection

A deep learning web app that detects plant diseases from leaf images and shows a Grad-CAM heatmap.

**Live app:** https://plant-disease-detections.streamlit.app/

## Features
- Upload a JPG or PNG leaf image
- Disease prediction with confidence score
- Grad-CAM heatmap showing what influenced the prediction
- Suggested action for each disease
- "Not sure" warning when confidence is below 70%

## Dataset
[PlantVillage (Kaggle)](https://www.kaggle.com/datasets/emmarex/plantdisease): 20,638 images in 15 classes (tomato, potato and bell pepper).

The project brief mentions about 54,000 images in 38 categories, but the linked dataset contains 15 classes.

Split: 70% train, 15% validation, 15% test (stratified).

## Model comparison

| Model | Best validation accuracy |
|---|---|
| Baseline CNN (10 epochs) | 72.51% |
| EfficientNetB0, frozen (5 epochs) | 90.18% |
| ResNet50, frozen (3 epochs) | 92.41% |
| EfficientNetB0, fine-tuned (5 more epochs) | **94.32%** |

## Test results (fine-tuned EfficientNetB0, 3,096 images)

| Metric | Score |
|---|---|
| Accuracy | 95.03% |
| Macro precision | 94.78% |
| Macro recall | 94.54% |
| Macro F1-score | 94.53% |

The weakest class is Tomato Early blight (80% recall).

## Run locally

Use Python 3.13.

```bash
git clone https://github.com/annuverma888/plant-disease-detection.git
cd plant-disease-detection
pip install -r requirements.txt
streamlit run app.py
```

## Project files
- `plant_disease.ipynb`: preprocessing, training and evaluation
- `app.py`: Streamlit app
- `efficientnet_finetuned.keras`: trained model
- `class_names.json`: class labels
- `requirements.txt`: dependencies

## Limitations
- PlantVillage photos have plain backgrounds, so accuracy on real farm photos may be lower.
- Only tomato, potato and bell pepper leaves are supported. Other images can still receive a confident but wrong label.
- The advice is general. Confirm with an agriculture expert before using any chemical.