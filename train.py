import time
from pathlib import Path
from dataclasses import asdict

import yaml

import torch
import torch.nn as nn
from torch.utils.data import Subset

from architectures.cnn import cnn_model
from architectures.cnn_bn import cnn_bn_model
from architectures.cnn_bn_dropout import cnn_bn_dropout_model
from architectures.big_cnn_bn_dropout import big_cnn_bn_dropout_model
from components.dataset import CatsDogsDataset, split_dataset, create_loader
from components.logger import Logger
from config import load_config, Config
from download_dataset import download_dataset
from utils import save_accuracy_plot, augment, create_experiment_folder

# Maps the value of --architecture to the function that builds the model
ARCHITECTURES = {
    "cnn": cnn_model,
    "cnn_bn": cnn_bn_model,   # cnn with batch normalization
    "cnn_bn_dropout": cnn_bn_dropout_model,   # cnn with batch normalization and dropout layer
    "big_cnn_bn_dropout": big_cnn_bn_dropout_model,   # same as above, with more filters
}

# Number of training images used to compute the mean and std. Reading all of them would take as long as an epoch
NORMALIZATION_IMAGES = 2000

device = "cuda" if torch.cuda.is_available() else "cpu"

def normalize(x, mean, std):
    """Convert uint8 images (0-255) to normalized floats."""
    return (x.float() / 255.0 - mean) / std


def evaluate(model: nn.Module, loader, mean, std) -> float:
    """Return the accuracy of the model on the images of the loader."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            outputs = model(normalize(x_batch, mean, std))
            correct += (outputs.argmax(1) == y_batch).sum().item()
            total += y_batch.size(0)

    return correct / total


def train(model: nn.Module, train_loader, val_loader, mean, std,
          config: Config, logger: Logger | None = None
    ):
    '''
    Train the model (in place) and evaluate it on the validation set (if there is one) after every epoch.
    Saves nothing to disk: the caller decides what to keep.

    Args:
        logger: prints the progress and (if enabled) writes it to the log file.
            None = only print, e.g. when train() is called from a notebook.

    Returns:
        history: {"epoch": [...], "train_accuracy": [...], "val_accuracy": [...]}
            "val_accuracy" is empty if there is no validation set.
    '''
    if logger is None:
        logger = Logger(log=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    
    history = {"epoch": [], "train_accuracy": [], "val_accuracy": []}
    
    steps_per_epoch = len(train_loader)
    one_tenth = max(1, steps_per_epoch // 10)


    # Create learning-rate scheduler
    if config.scheduler == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer=optimizer,
            max_lr=config.lr,
            epochs=config.epochs,
            steps_per_epoch=steps_per_epoch
        )
    elif config.scheduler == "none":
        scheduler = None
    else:
        raise ValueError(f"Unknown scheduler: {config.scheduler}")

    time_start = time.time()
    for epoch in range(1, config.epochs + 1):
        # Activates training mode
        model.train()
        correct = torch.tensor(0, device=device)
        total = 0

        # The loader shuffles the train set in every epoch, in order to force generalization
        for step, (x_batch, y_batch) in enumerate(train_loader):
            x_batch = normalize(x_batch.to(device), mean, std)
            y_batch = y_batch.to(device)

            # Random flip + crop, per image. A new random version every time (train set only)
            if config.augment:
                x_batch = augment(x_batch)

            outputs = model(x_batch)             # 1. Predict. Here we get raw logits!
            loss = criterion(outputs, y_batch)   # 2. How wrong they are
            optimizer.zero_grad()                # 3. Clear old gradients
            loss.backward()                      # 4. Compute new gradients
            optimizer.step()                     # 5. Update the weights (back propagation)
            if scheduler is not None:
                scheduler.step()                 # 6. Update the learning rate {once per batch}

            # Find how many images are classified to the right class
            correct += (outputs.argmax(1) == y_batch).sum() # No item() here, because CPU would have to wait GPU to pass the input through the model, before preparing the next batch
            total += y_batch.size(0)

            if step % one_tenth == 0:
                logger.print(f"step {step:2d}/{steps_per_epoch} ({(step/steps_per_epoch*100):.1f}%)", log=False)

        train_accuracy = correct.item() / total # Now get item()
        history["train_accuracy"].append(train_accuracy)

        history["epoch"].append(epoch)

        message = f"Epoch {epoch}/{config.epochs} | train accuracy = {train_accuracy:.3f}"
        if len(val_loader) > 0:
            val_accuracy = evaluate(model, val_loader, mean, std)
            history["val_accuracy"].append(val_accuracy)
            message += f" | validation accuracy = {val_accuracy:.3f}"

        logger.print(f"{message} | lr = {optimizer.param_groups[0]['lr']:.5f}")

    time_end = time.time()
    logger.print(f"Total training time: {(time_end - time_start) / 60:.1f} min")

    return history

def load_data(data_dir):
    # data_dir must contain the folder "PetImages". If it is missing, it gets downloaded there
    return CatsDogsDataset(download_dataset(data_dir))


def compute_mean_std(loader):
    """Return the mean and std of every channel, for pixels in [0, 1]."""
    total, total_squared, n = torch.zeros(3), torch.zeros(3), 0

    for x_batch, _ in loader:
        x_batch = x_batch.float() / 255.0
        total += x_batch.mean(dim=(2, 3)).sum(dim=0)
        total_squared += (x_batch ** 2).mean(dim=(2, 3)).sum(dim=0)
        n += x_batch.size(0)

    mean = total / n
    std = (total_squared / n - mean ** 2).sqrt()

    return mean, std


def main():
    config = load_config()

    # Same seed and settings = same results
    torch.manual_seed(config.seed)
    torch.backends.cudnn.deterministic = True

    experiment_folder = create_experiment_folder(config)
    logger = Logger(log=config.log, output_dir=experiment_folder)
    logger.print(f"Logging = {config.log}", log=False)
    if config.log:
        logger.print(f"Logs file: {logger.file}", log=False)
    logger.print([f"Device = {device}", f"Architecture = {config.architecture}"])

    # Save the final settings (defaults + yaml + command-line overrides) before training,
    # so the folder documents the run even if it crashes
    with open(Path(experiment_folder, "config.yaml"), "w") as f:
        yaml.safe_dump(asdict(config), f, sort_keys=False)

    torch.set_num_threads(4)

    dataset = load_data(config.data_dir)
    train_set, val_set, test_set = split_dataset(
        dataset, config.train_split, config.val_split, config.test_split, config.seed
    )
    logger.print(f"Images: train = {len(train_set)}, validation = {len(val_set)}, test = {len(test_set)}")

    train_loader = create_loader(train_set, config.batch_size, config.num_workers, shuffle=True)
    val_loader = create_loader(val_set, config.batch_size, config.num_workers)
    test_loader = create_loader(test_set, config.batch_size, config.num_workers)

    # The same mean and std are needed in order to use the model on new images
    sample = Subset(train_set, range(min(NORMALIZATION_IMAGES, len(train_set))))
    mean, std = compute_mean_std(create_loader(sample, config.batch_size, config.num_workers))
    with open(Path(experiment_folder, "normalization.yaml"), "w") as f:
        yaml.safe_dump({"mean": mean.tolist(), "std": std.tolist()}, f)

    model = ARCHITECTURES[config.architecture]()
    model.to(device)

    mean = mean.view(1, 3, 1, 1).to(device)
    std = std.view(1, 3, 1, 1).to(device)

    history = train(model, train_loader, val_loader, mean, std, config, logger)

    if len(test_loader) > 0:
        test_accuracy = evaluate(model, test_loader, mean, std)
        logger.print(f"Test accuracy = {test_accuracy:.3f}")

    # Save the experiment's outputs
    model_path = Path(experiment_folder, "model.pt")
    torch.save(model.state_dict(), model_path)
    logger.print(f"Saved weights to {model_path}")
    save_accuracy_plot(history, Path(experiment_folder, "accuracy.png"))


if __name__ == "__main__":
    main()
