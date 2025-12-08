import torch.nn as nn
from torchvision import models

def build_resnet18(num_classes=10):
    model = models.resnet18(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
