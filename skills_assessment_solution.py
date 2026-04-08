#!/usr/bin/env python3
"""Skill assessment solver: privacy-preserving Fashion-MNIST model.

- Uses the exact required FashionMNISTCNN architecture.
- Trains with DP-SGD (Opacus) to reduce MIA advantage.
- Saves safetensors and submits to challenge endpoint.
"""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass

import numpy as np
import requests
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from safetensors.torch import save_file
from torch.utils.data import DataLoader


@dataclass
class TrainConfig:
    seed: int = 1337
    batch_size: int = 256
    epochs: int = 18
    lr: float = 0.08
    momentum: float = 0.9
    weight_decay: float = 1e-4

    # DP settings
    target_epsilon: float = 6.0
    delta: float = 1e-5
    max_grad_norm: float = 1.0

    # Runtime
    upload_timeout_sec: int = 600
    num_workers: int = 2


class FashionMNISTCNN(nn.Module):
    def __init__(self):
        super(FashionMNISTCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 3 * 3, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(-1, 64 * 3 * 3)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_data_loaders(batch_size: int, num_workers: int, data_root: str = "data") -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ]
    )

    train_dataset = torchvision.datasets.FashionMNIST(
        root=data_root, train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.FashionMNIST(
        root=data_root, train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def collect_confidences(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    values = []
    with torch.no_grad():
        for images, _labels in loader:
            images = images.to(device, non_blocking=True)
            probs = torch.softmax(model(images), dim=1)
            values.append(probs.max(dim=1).values.cpu().numpy())
    return np.concatenate(values, axis=0)


def compute_mia_advantage(model: nn.Module, train_loader: DataLoader, test_loader: DataLoader, device: torch.device, max_samples: int = 10000) -> tuple[float, float]:
    train_conf = collect_confidences(model, train_loader, device)
    test_conf = collect_confidences(model, test_loader, device)

    n = min(len(train_conf), len(test_conf), max_samples)
    train_conf = train_conf[:n]
    test_conf = test_conf[:n]

    scores = np.concatenate([train_conf, test_conf])
    labels = np.concatenate([np.ones(n, dtype=np.int64), np.zeros(n, dtype=np.int64)])

    best_acc = 0.5
    for t in np.unique(scores):
        preds = (scores >= t).astype(np.int64)
        acc = float((preds == labels).mean())
        if acc > best_acc:
            best_acc = acc

    return best_acc, max(0.0, best_acc - 0.5)


def submit_model(base_url: str, model_path: str, timeout_sec: int) -> dict:
    with open(model_path, "rb") as f:
        resp = requests.post(
            f"{base_url}/submit",
            files={"defended_model": (os.path.basename(model_path), f, "application/octet-stream")},
            timeout=timeout_sec,
        )
    try:
        return resp.json()
    except Exception:
        return {"status_code": resp.status_code, "text": resp.text}


def get_baseline_info(base_url: str) -> dict:
    try:
        return requests.get(f"{base_url}/baseline", timeout=30).json()
    except Exception as exc:
        return {"error": str(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Skill assessment solver")
    parser.add_argument("--base-url", default="http://154.57.164.67:31612")
    parser.add_argument("--model-out", default="defended_model.safetensors")
    parser.add_argument("--no-submit", action="store_true", help="Train and save only")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--target-epsilon", type=float, default=None)
    args = parser.parse_args()

    cfg = TrainConfig()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.target_epsilon is not None:
        cfg.target_epsilon = args.target_epsilon

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    health = requests.get(f"{args.base_url}/health", timeout=30).json()
    baseline = get_baseline_info(args.base_url)
    print("Health:", health)
    print("Baseline:", baseline)

    train_loader, test_loader = get_data_loaders(cfg.batch_size, cfg.num_workers)

    model = FashionMNISTCNN().to(device)
    model = ModuleValidator.fix(model)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
    )

    privacy_engine = PrivacyEngine(accountant="rdp")
    model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        target_epsilon=cfg.target_epsilon,
        target_delta=cfg.delta,
        epochs=cfg.epochs,
        max_grad_norm=cfg.max_grad_norm,
    )

    criterion = nn.CrossEntropyLoss()

    print(
        f"Training DP-SGD model (epochs={cfg.epochs}, target_epsilon={cfg.target_epsilon}, "
        f"delta={cfg.delta}, max_grad_norm={cfg.max_grad_norm})"
    )
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        correct = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        eps = privacy_engine.get_epsilon(cfg.delta)
        train_acc = correct / max(total, 1)
        avg_loss = total_loss / max(total, 1)
        print(f"Epoch {epoch:02d}/{cfg.epochs} | loss={avg_loss:.4f} | train_acc={train_acc:.4f} | eps={eps:.4f}")

    final_eps = privacy_engine.get_epsilon(cfg.delta)

    # Evaluate local metrics before submission.
    test_acc = evaluate_accuracy(model, test_loader, device)
    mia_attack_acc, mia_adv = compute_mia_advantage(model, train_loader, test_loader, device)

    baseline_adv = baseline.get("baseline_mia_advantage") if isinstance(baseline, dict) else None
    if isinstance(baseline_adv, (int, float)):
        improvement_ratio = (baseline_adv - mia_adv) / baseline_adv if baseline_adv > 0 else 0.0
    else:
        improvement_ratio = float("nan")

    print("\nLocal evaluation:")
    print(f"  test_accuracy     : {test_acc:.4f}")
    print(f"  mia_attack_acc    : {mia_attack_acc:.4f}")
    print(f"  mia_advantage     : {mia_adv:.4f}")
    print(f"  baseline_adv      : {baseline_adv}")
    print(f"  improvement_ratio : {improvement_ratio:.4f}")
    print(f"  epsilon           : {final_eps:.4f}")
    print(f"  meets_acc>=0.70   : {test_acc >= 0.70}")
    print(f"  meets_improve>=0.40: {improvement_ratio >= 0.40 if not np.isnan(improvement_ratio) else 'unknown'}")

    # Save required artifact.
    state_dict = model._module.state_dict() if hasattr(model, "_module") else model.state_dict()
    save_file(state_dict, args.model_out)
    print(f"Saved model: {args.model_out} ({os.path.getsize(args.model_out) / 1024:.1f} KB)")

    if args.no_submit:
        return 0

    result = submit_model(args.base_url, args.model_out, cfg.upload_timeout_sec)
    print("\nSubmit response:")
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
