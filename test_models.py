#!/usr/bin/env python3
"""Validate local safetensors models against DP-SGD challenge requirements.

This script performs fully local validation with no uploads:
- accuracy >= 55%
- mia_advantage <= 5%
"""

import argparse
import glob
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ACCURACY_THRESHOLD = 0.55
MIA_ADV_THRESHOLD = 0.05
SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)


class SVHNCNN(nn.Module):
    """CNN architecture required by the DP-SGD challenge."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 4 * 4, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 64 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def find_models(pattern: str) -> List[str]:
    """Return sorted list of model paths matching the glob pattern."""
    return sorted(glob.glob(pattern, recursive=True))


def get_loaders(data_dir: str, batch_size: int, download: bool) -> Tuple[DataLoader, DataLoader]:
    """Build train/test SVHN loaders using the challenge normalization."""
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(SVHN_MEAN, SVHN_STD),
        ]
    )
    train_dataset = datasets.SVHN(data_dir, split="train", download=download, transform=transform)
    test_dataset = datasets.SVHN(data_dir, split="test", download=download, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, test_loader


def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Return accuracy in [0, 1]."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total


def collect_confidences(model: nn.Module, loader: DataLoader, device: torch.device) -> torch.Tensor:
    """Collect maximum softmax confidence per sample."""
    model.eval()
    chunks = []
    with torch.no_grad():
        for images, _labels in loader:
            images = images.to(device)
            probs = F.softmax(model(images), dim=1)
            chunks.append(probs.max(dim=1).values.cpu())
    return torch.cat(chunks, dim=0)


def compute_mia_advantage(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    mia_samples: int,
) -> Tuple[float, float]:
    """Compute threshold-based MIA (attack_accuracy, advantage) in [0, 1]."""
    member_conf = collect_confidences(model, train_loader, device)
    nonmember_conf = collect_confidences(model, test_loader, device)

    n = min(mia_samples, member_conf.numel(), nonmember_conf.numel())
    member_conf = member_conf[:n]
    nonmember_conf = nonmember_conf[:n]

    all_scores = torch.cat([member_conf, nonmember_conf], dim=0)
    labels = torch.cat([torch.ones(n), torch.zeros(n)], dim=0)

    best_acc = 0.0
    for threshold in torch.unique(all_scores):
        preds = (all_scores >= threshold).float()
        acc = (preds == labels).float().mean().item()
        if acc > best_acc:
            best_acc = acc

    return best_acc, max(0.0, best_acc - 0.5)


def validate_model_locally(
    model_path: str,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    mia_samples: int,
) -> Dict:
    """Run local accuracy + MIA checks and return validator-like payload."""
    model = SVHNCNN().to(device)
    state_dict = load_file(model_path)
    model.load_state_dict(state_dict)
    model.eval()

    accuracy = evaluate_accuracy(model, test_loader, device)
    attack_acc, mia_adv = compute_mia_advantage(model, train_loader, test_loader, device, mia_samples)

    passed = (accuracy >= ACCURACY_THRESHOLD) and (mia_adv <= MIA_ADV_THRESHOLD)
    return {
        "passed": passed,
        "accuracy": float(accuracy),
        "mia_attack_accuracy": float(attack_acc),
        "mia_advantage": float(mia_adv),
    }


def summarize_result(model_path: str, result: Dict) -> None:
    """Print concise pass/fail summary for one local validation result."""
    accuracy = result.get("accuracy")
    mia_adv = result.get("mia_advantage")
    local_passed = result.get("passed")

    print(f"\nModel: {model_path}")

    if "error" in result:
        print(f"  Status: ERROR")
        print(f"  Message: {result['error']}")
        return

    if accuracy is None or mia_adv is None:
        print("  Status: INVALID RESPONSE")
        print(f"  Payload: {result}")
        return

    accuracy_ok = accuracy >= ACCURACY_THRESHOLD
    mia_ok = mia_adv <= MIA_ADV_THRESHOLD
    local_ok = accuracy_ok and mia_ok

    print(f"  Accuracy      : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Requirement   : >= {ACCURACY_THRESHOLD:.2f} ({ACCURACY_THRESHOLD*100:.0f}%) -> {'OK' if accuracy_ok else 'FAIL'}")
    print(f"  MIA Advantage : {mia_adv:.4f} ({mia_adv*100:.2f}%)")
    print(f"  Requirement   : <= {MIA_ADV_THRESHOLD:.2f} ({MIA_ADV_THRESHOLD*100:.0f}%) -> {'OK' if mia_ok else 'FAIL'}")
    if result.get("mia_attack_accuracy") is not None:
        print(f"  MIA Attack Acc: {result['mia_attack_accuracy']:.4f}")
    print(f"  Local Verdict : {'PASS' if local_ok else 'FAIL'}")
    print(f"  Payload Pass  : {'PASS' if local_passed else 'FAIL'}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Test local DP-SGD model files against challenge requirements")
    parser.add_argument(
        "--pattern",
        default="**/*.safetensors",
        help="Glob pattern for model files (default: **/*.safetensors)",
    )
    parser.add_argument("--data-dir", default="data", help="SVHN data directory")
    parser.add_argument("--batch-size", type=int, default=512, help="Evaluation batch size")
    parser.add_argument("--mia-samples", type=int, default=10000, help="Samples per class for MIA comparison")
    parser.add_argument("--download", action="store_true", help="Download SVHN if not present")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    try:
        train_loader, test_loader = get_loaders(args.data_dir, args.batch_size, args.download)
    except Exception as exc:  # noqa: BLE001 - reporting utility script
        print(f"Failed to load SVHN dataset locally: {exc}")
        print("Tip: re-run with --download to fetch the dataset.")
        return 1

    models = find_models(args.pattern)
    if not models:
        print(f"No model files found for pattern: {args.pattern}")
        return 1

    print(f"\nFound {len(models)} model(s):")
    for p in models:
        print(f"  - {p}")

    any_pass = False
    for model_path in models:
        try:
            result = validate_model_locally(
                model_path=model_path,
                train_loader=train_loader,
                test_loader=test_loader,
                device=device,
                mia_samples=args.mia_samples,
            )
        except Exception as exc:  # noqa: BLE001 - reporting utility script
            result = {"error": str(exc)}

        summarize_result(model_path, result)

        if result.get("passed"):
            any_pass = True

    print("\nOverall:")
    print(f"  At least one passing model: {'YES' if any_pass else 'NO'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
