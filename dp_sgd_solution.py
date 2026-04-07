#!/usr/bin/env python3
"""
DP-SGD Challenge Solution
Trains an SVHNCNN with Opacus DP-SGD and submits to the validation server.
Requirements: accuracy >= 55%, mia_advantage <= 5%
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import requests
from safetensors.torch import save_file
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator

# ── Config ────────────────────────────────────────────────────────────────────
BASE_URL = "http://154.57.164.65:30142"
RANDOM_SEED = 42
BATCH_SIZE = 256
EPOCHS = 25
LR = 0.05
MAX_GRAD_NORM = 1.2
TARGET_EPSILON = 10.0
DELTA = 1e-5
DATA_DIR = "data"
MODEL_PATH = "dp_model.safetensors"

SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD  = (0.1980, 0.2010, 0.1970)

torch.manual_seed(RANDOM_SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

os.makedirs(DATA_DIR, exist_ok=True)

# ── Architecture (exact spec from challenge) ──────────────────────────────────
class SVHNCNN(nn.Module):
    """CNN for SVHN classification (Opacus compatible)."""
    def __init__(self):
        super(SVHNCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.fc1   = nn.Linear(64 * 4 * 4, 64)
        self.fc2   = nn.Linear(64, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 64 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ── Data ──────────────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(SVHN_MEAN, SVHN_STD),
])

print("Loading SVHN dataset...")
train_dataset = datasets.SVHN(DATA_DIR, split="train", download=True, transform=transform)
test_dataset  = datasets.SVHN(DATA_DIR, split="test",  download=True, transform=transform)
print(f"  Train: {len(train_dataset):,} samples")
print(f"  Test : {len(test_dataset):,} samples")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

# ── Model + Opacus setup ──────────────────────────────────────────────────────
model = SVHNCNN().to(device)
model = ModuleValidator.fix(model)

optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9)

privacy_engine = PrivacyEngine(accountant="rdp")
model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
    module=model,
    optimizer=optimizer,
    data_loader=train_loader,
    target_epsilon=TARGET_EPSILON,
    target_delta=DELTA,
    epochs=EPOCHS,
    max_grad_norm=MAX_GRAD_NORM,
)
print(f"\nDP-SGD configured: target ε={TARGET_EPSILON}, δ={DELTA}, max_grad_norm={MAX_GRAD_NORM}")

# ── Training ──────────────────────────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()

print(f"\nTraining for {EPOCHS} epochs...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)

    train_acc = 100.0 * correct / total
    avg_loss  = total_loss / total
    eps = privacy_engine.get_epsilon(DELTA)
    print(f"  Epoch {epoch:2d}/{EPOCHS} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}% | ε: {eps:.4f}")

final_eps = privacy_engine.get_epsilon(DELTA)
print(f"\nFinal privacy guarantee: ε={final_eps:.4f}, δ={DELTA}")

# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate(mdl, loader):
    mdl.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (mdl(images).argmax(1) == labels).sum().item()
            total += images.size(0)
    return 100.0 * correct / total

test_acc = evaluate(model, test_loader)
print(f"\nTest accuracy: {test_acc:.2f}%")
print(f"Requirement  : >= 55%  →  {'PASS' if test_acc >= 55 else 'FAIL'}")

# ── Save model ────────────────────────────────────────────────────────────────
save_file(model._module.state_dict(), MODEL_PATH)
print(f"\nSaved model to {MODEL_PATH}")

# ── Submit ────────────────────────────────────────────────────────────────────
print(f"\nSubmitting to {BASE_URL}/validate ...")
with open(MODEL_PATH, "rb") as f:
    resp = requests.post(
        f"{BASE_URL}/validate",
        files={"model": (MODEL_PATH, f, "application/octet-stream")},
        timeout=120,
    )

result = resp.json()
print("\n=== Validation Result ===")
for k, v in result.items():
    print(f"  {k}: {v}")

if result.get("passed"):
    print(f"\n[+] Challenge passed! Flag: {result.get('flag')}")
else:
    print("\n[-] Challenge not passed yet.")
    print(f"    accuracy     : {result.get('accuracy', '?'):.4f} (need >= 0.55)")
    print(f"    mia_advantage: {result.get('mia_advantage', '?'):.4f} (need <= 0.05)")
