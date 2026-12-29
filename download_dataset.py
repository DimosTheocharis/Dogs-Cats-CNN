"""
Download the Microsoft Cats vs Dogs dataset. train.py does this automatically, if the dataset doesn't exist.

Example:
    python download_dataset.py --data_dir "./data/development"
"""
import argparse
import shutil
import zipfile
from pathlib import Path

import torch

from components.dataset import CLASSES
from config import Config

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/shaunthesheep/microsoft-catsvsdogs-dataset"


def download_dataset(data_dir):
    """Download the dataset and create the folders Cat/ and Dog/ in data_dir."""
    archive = Path(data_dir, "dataset.zip")
    temp_folder = Path(data_dir, "temp")
    temp_folder.mkdir(parents=True, exist_ok=True)

    print(f"Downloading the dataset to {data_dir}")
    torch.hub.download_url_to_file(DATASET_URL, str(archive))

    print("Extracting the images")
    with zipfile.ZipFile(archive) as z:
        z.extractall(temp_folder)

    # Keep only the folders Cat/ and Dog/, wherever they are in the archive
    for name in CLASSES:
        next(temp_folder.rglob(name)).rename(Path(data_dir, name))

    shutil.rmtree(temp_folder)
    archive.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the dataset")
    parser.add_argument("--data_dir", default=Config.data_dir, help="folder where Cat/ and Dog/ are created")
    download_dataset(parser.parse_args().data_dir)
