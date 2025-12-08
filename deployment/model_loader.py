import sys, os
sys.path.append(os.path.abspath(".."))

import torch
from torchvision import transforms
from PIL import Image
from models.resnet_finetune import build_resnet18

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def load_model():
    model = build_resnet18(num_classes=10)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "..", "saved_models", "resnet18_cifar10.pth")
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model

def predict(model, img: Image.Image):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
    ])
    x = transform(img).unsqueeze(0)
    outputs = model(x)
    _, pred = torch.max(outputs, 1)
    return CLASSES[pred.item()]
