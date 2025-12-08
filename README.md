# CIFAR-10 Image Classifier  
CSCI 4050U – Final Project (2025)

The two neural network architectures used in this project to compare image classification on the CIFAR-10 dataset are a custom Convolutional Neural Network (CNN) and a fine-tuned ResNet-18. The most successful model is implemented in Flask-based web application which does real-time predictions on uploaded images.

---

## Problem Description
The goal of this project is to classify 32×32 colour images into one of **10 CIFAR‑10 categories**:

**airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck**

It is a guided learning task in which a model is expected to learn to identify patterns based on training images that have labels and apply them to unknown data. The project assesses the model depth and transfer learning by comparing a baseline CNN and a fine-tuned ResNet-18.

---

## Dataset: CIFAR‑10
- 60,000 images (50,000 training / 10,000 testing)  
- 10 balanced classes  
- 32×32 RGB images  
- Common benchmark for computer vision tasks  

Data augmentation used:
- Random horizontal flip  
- Random cropped padding  

---

## Models Implemented

### **1 Custom CNN (Baseline)**
A small convolutional network built from scratch to establish baseline performance.

### **2 ResNet‑18 (Transfer Learning)**
A pretrained ImageNet model adapted for CIFAR‑10 by replacing the final fully connected layer with a 10‑class output layer.

ResNet‑18 achieves significantly higher accuracy due to its residual connections and deeper architecture.

---

## Features
- Automated CIFAR‑10 download and preprocessing  
- Data augmentation for improved generalization  
- Custom CNN architecture in PyTorch  
- Fine‑tuned ResNet‑18 with transfer learning  
- Accuracy and loss comparison between models  
- Flask web application for real‑time image predictions  

---

## Training & Evaluation
All training and evaluation code is contained in `training.ipynb`, including:

- Training loops for both models  
- Accuracy and loss tracking  
- Test set evaluation  
- Saving trained model weights to `saved_models/`

Saved models:
- `cnn_cifar10.pth`  
- `resnet18_cifar10.pth` (used for deployment)

---

## Deployment (Flask Web App)
A simple web interface allows users to upload an image and receive a predicted CIFAR‑10 class.

Run the app:

```bash
cd deployment
python app.py
```

Then open:

```
http://127.0.0.1:5000
```

---

## Repository Structure
```text
CIFAR10-Classifier/
├── README.md
├── requirements.txt
├── training.ipynb
├── models/
│   ├── cnn_model.py
│   ├── resnet_finetune.py
│   └── __init__.py
├── utils/
│   ├── data_loader.py
│   ├── train_utils.py
│   └── __init__.py
├── saved_models/
│   ├── cnn_cifar10.pth
│   └── resnet18_cifar10.pth
├── deployment/
│   ├── app.py
│   ├── model_loader.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       └── style.css
└── demo_images/
```

---

## How to Run

### Install dependencies:
```bash
pip install -r requirements.txt
```

### Train models:
```bash
jupyter notebook training.ipynb
```

### Launch the web app:
```bash
cd deployment
python app.py
```

---

## Demo Video & Slides
Links will be added upon submission.

---

## Author
**Mankirat Mann**  
CSCI 4050U – Machine Learning