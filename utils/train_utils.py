import torch
import torch.nn.functional as F
from tqdm import tqdm

def train(model, loader, optimizer, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0

    for imgs, labels in tqdm(loader, desc="Training"):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = F.cross_entropy(outputs, labels)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item()
        _, preds = outputs.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()

    accuracy = correct / total
    avg_loss = loss_sum / len(loader)

    return accuracy, avg_loss


def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Evaluating"):
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, preds = outputs.max(1)

            total += labels.size(0)
            correct += preds.eq(labels).sum().item()

    accuracy = correct / total
    return accuracy
