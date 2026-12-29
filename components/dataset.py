from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.transforms.functional import pil_to_tensor

CLASSES = ["Cat", "Dog"]   # the position of each class is its label
IMAGE_SIZE = 128
EXTENSIONS = [".jpg", ".jpeg", ".png"]


def dataset_exists(data_dir) -> bool:
    """Return True if data_dir contains the folders Cat/ and Dog/ and they are not empty."""
    folders = [Path(data_dir, name) for name in CLASSES]
    return all(folder.is_dir() and any(folder.iterdir()) for folder in folders)


class CatsDogsDataset(Dataset):
    """
    Images of cats and dogs, read from the disk one by one when they are needed.

    Args:
        folder: must contain one folder per class, Cat/ and Dog/.
    """
    def __init__(self, folder):
        self.paths, self.labels = [], []

        for label, name in enumerate(CLASSES):
            for path in sorted(Path(folder, name).iterdir()):
                # Some images of the dataset are empty files
                if path.suffix.lower() in EXTENSIONS and path.stat().st_size > 0:
                    self.paths.append(path)
                    self.labels.append(label)

        if not self.paths:
            raise ValueError(f"No images found in {folder}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        """Return the image as uint8 (3, 128, 128) and its label."""
        with Image.open(self.paths[index]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")

        # Keep the central square, so that the animal is not stretched
        im = ImageOps.fit(im, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BICUBIC)

        return pil_to_tensor(im), self.labels[index]


def split_dataset(dataset, train_split, val_split, test_split, seed):
    """Shuffle the dataset and split it to train, validation and test set."""
    n = len(dataset)
    n_train = round(train_split * n)
    n_val = round(val_split * n)
    n_test = round(test_split * n)

    # The test set is taken first, so it stays the same when only train_split and val_split change
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    test_set = Subset(dataset, perm[:n_test])
    val_set = Subset(dataset, perm[n_test : n_test + n_val])
    train_set = Subset(dataset, perm[n_test + n_val : n_test + n_val + n_train])

    return train_set, val_set, test_set


def create_loader(dataset, batch_size, num_workers=0, shuffle=False) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and len(dataset) > 0,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,      # keep the workers alive between epochs
        pin_memory=torch.cuda.is_available()     # faster copy to the GPU
    )
