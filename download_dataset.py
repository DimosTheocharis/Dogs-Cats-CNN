"""
Download the Microsoft Cats vs Dogs dataset and extract its images.

train.py does this automatically. Use this script only to prepare the dataset without training.

Example:
    python download_dataset.py --data_dir "./data"
"""
import argparse
import zipfile
from pathlib import Path

import torch

from config import Config

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/shaunthesheep/microsoft-catsvsdogs-dataset"


def download_dataset(data_dir) -> Path:
    """Download the archive in data_dir and extract it there, if needed. Return the folder with the images."""
    archive = Path(data_dir, "cats_vs_dogs.zip")
    images_folder = Path(data_dir, "PetImages")
    if images_folder.exists():
        return images_folder

    if not archive.exists():
        print(f"Downloading the dataset to {archive}")
        archive.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(DATASET_URL, str(archive))

    # Extract to a temporary folder, so that PetImages exists only if the extraction was completed
    print(f"Extracting the images to {images_folder}")
    temp_folder = Path(data_dir, "temp")
    with zipfile.ZipFile(archive) as z:
        z.extractall(temp_folder, [name for name in z.namelist() if name.endswith(".jpg")])
    Path(temp_folder, "PetImages").rename(images_folder)
    temp_folder.rmdir()

    return images_folder


def main():
    parser = argparse.ArgumentParser(description="Download the dataset and extract its images")
    parser.add_argument("--data_dir", default=Config.data_dir, help="folder where the dataset is saved")
    args = parser.parse_args()

    print(f"The images are in {download_dataset(args.data_dir)}")


if __name__ == "__main__":
    main()
