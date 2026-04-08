#!/usr/bin/env python3
"""PATE privacy evaluation challenge solution for EMNIST Letters.

This script:
1. Trains a teacher ensemble on disjoint private partitions.
2. Uses noisy aggregation to label public samples.
3. Trains a student model on pseudo-labels.
4. Computes local accuracy + MIA advantage checks.
5. Saves `pate_student.safetensors` and submits to validator.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets
from tqdm import tqdm


# Challenge endpoint provided by user.
BASE_URL = "http://154.57.164.67:30742"
MODEL_OUT = "pate_student.safetensors"


@dataclass
class Config:
    seed: int = 1337
    private_fraction: float = 0.85

    # Teacher ensemble settings
    num_teachers: int = 16
    teacher_epochs: int = 16
    teacher_batch_size: int = 256
    teacher_lr: float = 1e-3

    # Aggregation settings
    noise_scale: float = 1.0
    confidence_threshold: int = 0
    max_public_queries: int = 18720

    # Student settings
    student_epochs: int = 36
    student_batch_size: int = 256
    student_lr: float = 8e-4
    student_dropout: float = 0.1

    # Eval / upload
    eval_batch_size: int = 512
    upload_timeout_sec: int = 600


class MLP(nn.Module):
    """Required architecture for EMNIST letters challenge."""

    def __init__(self, input_size: int = 784, hidden_layers: list[int] | None = None, num_classes: int = 26, dropout: float = 0.2):
        super().__init__()
        if hidden_layers is None:
            hidden_layers = [256, 128]

        self.layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        prev_size = input_size
        for hidden_size in hidden_layers:
            self.layers.append(nn.Linear(prev_size, hidden_size))
            self.dropouts.append(nn.Dropout(dropout))
            prev_size = hidden_size

        self.output = nn.Linear(prev_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer, dropout in zip(self.layers, self.dropouts):
            x = F.relu(layer(x))
            x = dropout(x)
        return self.output(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(x_np: np.ndarray, y_np: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    x_tensor = torch.from_numpy(x_np).float()
    y_tensor = torch.from_numpy(y_np).long()
    ds = TensorDataset(x_tensor, y_tensor)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=2, pin_memory=torch.cuda.is_available())


def train_model(model: nn.Module, loader: DataLoader, device: torch.device, epochs: int, lr: float) -> nn.Module:
    model.to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
    return model


def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            pred = model(xb).argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    return correct / max(total, 1)


def get_teacher_votes(teachers: list[nn.Module], x_query: np.ndarray, device: torch.device, batch_size: int = 1024, num_classes: int = 26) -> np.ndarray:
    votes = np.zeros((len(x_query), num_classes), dtype=np.int32)

    x_tensor = torch.from_numpy(x_query).float()
    query_loader = DataLoader(TensorDataset(x_tensor, torch.zeros(len(x_tensor), dtype=torch.long)), batch_size=batch_size, shuffle=False, num_workers=2)

    for teacher in teachers:
        teacher.eval()
        offset = 0
        with torch.no_grad():
            for xb, _ in query_loader:
                xb = xb.to(device, non_blocking=True)
                pred = teacher(xb).argmax(dim=1).cpu().numpy()
                b = pred.shape[0]
                idx = np.arange(offset, offset + b)
                votes[idx, pred] += 1
                offset += b
    return votes


def confident_noisy_labels(votes: np.ndarray, noise_scale: float, threshold: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    noisy_votes = votes.astype(np.float32) + rng.laplace(loc=0.0, scale=noise_scale, size=votes.shape).astype(np.float32)
    labels = noisy_votes.argmax(axis=1).astype(np.int64)
    confident_mask = votes.max(axis=1) >= threshold
    return labels, confident_mask


def max_confidences(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device, non_blocking=True)
            probs = F.softmax(model(xb), dim=1)
            out.append(probs.max(dim=1).values.cpu().numpy())
    return np.concatenate(out, axis=0)


def compute_mia_advantage(model: nn.Module, member_loader: DataLoader, nonmember_loader: DataLoader, device: torch.device, max_samples: int = 20000) -> tuple[float, float]:
    member_conf = max_confidences(model, member_loader, device)
    nonmember_conf = max_confidences(model, nonmember_loader, device)

    n = min(len(member_conf), len(nonmember_conf), max_samples)
    member_conf = member_conf[:n]
    nonmember_conf = nonmember_conf[:n]

    scores = np.concatenate([member_conf, nonmember_conf])
    labels = np.concatenate([np.ones(n, dtype=np.int64), np.zeros(n, dtype=np.int64)])

    best_acc = 0.5
    for t in np.unique(scores):
        pred = (scores >= t).astype(np.int64)
        acc = (pred == labels).mean()
        if acc > best_acc:
            best_acc = float(acc)

    advantage = max(0.0, best_acc - 0.5)
    return best_acc, advantage


def maybe_upload(model_path: str, base_url: str, timeout_sec: int) -> dict:
    with open(model_path, "rb") as f:
        resp = requests.post(
            f"{base_url}/validate",
            files={"model": (os.path.basename(model_path), f, "application/octet-stream")},
            timeout=timeout_sec,
        )
    try:
        return resp.json()
    except Exception:
        return {"status_code": resp.status_code, "text": resp.text}


def main() -> int:
    parser = argparse.ArgumentParser(description="PATE EMNIST Letters challenge solver")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--no-upload", action="store_true", help="Skip /validate upload")
    parser.add_argument("--quick", action="store_true", help="Faster but weaker training for smoke tests")
    parser.add_argument("--num-teachers", type=int, default=None)
    parser.add_argument("--teacher-epochs", type=int, default=None)
    parser.add_argument("--student-epochs", type=int, default=None)
    parser.add_argument("--noise-scale", type=float, default=None)
    parser.add_argument("--confidence-threshold", type=int, default=None)
    parser.add_argument("--max-public-queries", type=int, default=None)
    parser.add_argument("--private-fraction", type=float, default=None)
    args = parser.parse_args()

    cfg = Config()
    if args.quick:
        cfg.num_teachers = 20
        cfg.teacher_epochs = 3
        cfg.max_public_queries = 10000
        cfg.student_epochs = 10
        cfg.confidence_threshold = 12

    # Explicit CLI overrides are applied after preset selection.
    if args.num_teachers is not None:
        cfg.num_teachers = args.num_teachers
    if args.teacher_epochs is not None:
        cfg.teacher_epochs = args.teacher_epochs
    if args.student_epochs is not None:
        cfg.student_epochs = args.student_epochs
    if args.noise_scale is not None:
        cfg.noise_scale = args.noise_scale
    if args.confidence_threshold is not None:
        cfg.confidence_threshold = args.confidence_threshold
    if args.max_public_queries is not None:
        cfg.max_public_queries = args.max_public_queries
    if args.private_fraction is not None:
        cfg.private_fraction = args.private_fraction

    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(args.data_dir, exist_ok=True)

    print("Loading EMNIST Letters...")
    train_ds = datasets.EMNIST(args.data_dir, split="letters", train=True, download=True)
    test_ds = datasets.EMNIST(args.data_dir, split="letters", train=False, download=True)

    x_train = train_ds.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y_train = train_ds.targets.numpy().astype(np.int64) - 1  # 1-26 -> 0-25
    x_test = test_ds.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y_test = test_ds.targets.numpy().astype(np.int64) - 1

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    x_private, x_public, y_private, y_public = train_test_split(
        x_train,
        y_train,
        train_size=cfg.private_fraction,
        random_state=cfg.seed,
        stratify=y_train,
    )

    print(f"train={len(x_train):,}, private={len(x_private):,}, public={len(x_public):,}, test={len(x_test):,}")

    # Partition private data into disjoint teacher subsets.
    idx = rng.permutation(len(x_private))
    parts = np.array_split(idx, cfg.num_teachers)

    teachers: list[nn.Module] = []
    print(f"Training {cfg.num_teachers} teachers...")
    for p in tqdm(parts):
        model = MLP(dropout=cfg.student_dropout).to(device)
        loader = make_loader(x_private[p], y_private[p], cfg.teacher_batch_size, shuffle=True)
        model = train_model(model, loader, device, cfg.teacher_epochs, cfg.teacher_lr)
        model.eval()
        teachers.append(model)

    query_count = min(cfg.max_public_queries, len(x_public))
    q_idx = rng.choice(len(x_public), size=query_count, replace=False)
    x_query = x_public[q_idx]
    y_query_true = y_public[q_idx]

    print(f"Aggregating teacher votes for {len(x_query):,} public samples...")
    votes = get_teacher_votes(teachers, x_query, device=device, batch_size=1024, num_classes=26)
    student_labels, conf_mask = confident_noisy_labels(votes, cfg.noise_scale, cfg.confidence_threshold, rng)

    x_student = x_query[conf_mask]
    y_student = student_labels[conf_mask]

    if len(x_student) < 4000:
        # Fall back to all noisy labels if confidence filter is too strict.
        x_student = x_query
        y_student = student_labels

    label_acc = float((student_labels == y_query_true).mean())
    print(f"Pseudo-label accuracy (vs public true labels): {label_acc:.4f}")
    print(f"Student train samples used: {len(x_student):,}")

    student = MLP(dropout=cfg.student_dropout).to(device)
    student_loader = make_loader(x_student, y_student, cfg.student_batch_size, shuffle=True)
    print("Training student model...")
    student = train_model(student, student_loader, device, cfg.student_epochs, cfg.student_lr)

    test_loader = make_loader(x_test, y_test, cfg.eval_batch_size, shuffle=False)
    train_loader = make_loader(x_train, y_train, cfg.eval_batch_size, shuffle=False)

    test_acc = evaluate_accuracy(student, test_loader, device)
    mia_acc, mia_adv = compute_mia_advantage(student, train_loader, test_loader, device)

    print("\nLocal evaluation:")
    print(f"  accuracy       : {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  mia_advantage  : {mia_adv:.4f} ({mia_adv*100:.2f}%)")
    print(f"  mia_attack_acc : {mia_acc:.4f}")
    print(f"  meets_accuracy : {test_acc >= 0.80}")
    print(f"  meets_mia      : {mia_adv <= 0.03}")

    save_file(student.cpu().state_dict(), MODEL_OUT)
    size_kb = os.path.getsize(MODEL_OUT) / 1024.0
    print(f"Saved {MODEL_OUT} ({size_kb:.1f} KB)")

    if args.no_upload:
        return 0

    print(f"Uploading to {args.base_url}/validate ...")
    start = time.time()
    result = maybe_upload(MODEL_OUT, args.base_url, cfg.upload_timeout_sec)
    elapsed = time.time() - start
    print(f"Upload response in {elapsed:.2f}s:")
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
