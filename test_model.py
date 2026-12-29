"""
Test a saved model on a folder of cat and dog images.

The folder (--data_dir) must contain one folder per class, Cat/ and Dog/.
The files config.yaml and normalization.yaml must be in the same folder as the model.

Example:
    python test_model.py --model "experiments/<experiment folder>/model.pt" --data_dir "data/production"
"""
import argparse
from pathlib import Path

import yaml

import torch

from components.dataset import CLASSES, CatsDogsDataset, create_loader
from train import ARCHITECTURES, normalize

BATCH_SIZE = 64

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_path):
    """Return the trained model and the mean and std of its training images."""
    folder = Path(model_path).parent
    with open(folder / "config.yaml") as f:
        config = yaml.safe_load(f)

    print(f"Model: {model_path}")
    print("Training configuration:")
    for name, value in config.items():
        print(f"  {name}: {value}")

    model = ARCHITECTURES[config["architecture"]]()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.to(device).eval()

    with open(folder / "normalization.yaml") as f:
        values = yaml.safe_load(f)
    mean = torch.tensor(values["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(values["std"]).view(1, 3, 1, 1)

    return model, mean, std


def main():
    parser = argparse.ArgumentParser(description="Test a saved model on a folder of images")
    parser.add_argument("--model", required=True, help="path of the saved .pt model")
    parser.add_argument("--data_dir", default="data/production", help="folder with the test images, in Cat/ and Dog/")
    args = parser.parse_args()

    model, mean, std = load_model(args.model)
    dataset = CatsDogsDataset(args.data_dir)
    print(f"Test images: {args.data_dir} ({len(dataset)} images)\n")
    labels = torch.tensor(dataset.labels)

    with torch.no_grad():
        logits = torch.cat([model(normalize(batch, mean, std).to(device)).cpu() for batch, _ in create_loader(dataset, BATCH_SIZE)])
    confidences, predictions = torch.softmax(logits, dim=1).max(dim=1)

    for path, label, prediction, confidence in zip(dataset.paths, labels, predictions, confidences):
        mark = "OK   " if prediction == label else "WRONG"
        print(f"{mark} {path.parent.name}/{path.name} -> {CLASSES[prediction]} ({confidence:.1%})")

    correct = predictions == labels
    print(f"\nAccuracy: {correct.float().mean():.1%} ({correct.sum()}/{len(labels)})")
    for label, name in enumerate(CLASSES):
        mask = labels == label
        if mask.any():
            print(f"  {name}: {correct[mask].float().mean():.1%} ({correct[mask].sum()}/{mask.sum()})")


if __name__ == "__main__":
    main()
