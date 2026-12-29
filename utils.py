import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from argparse import Namespace
from pathlib import Path
from datetime import datetime

from config import Config

def save_accuracy_plot(history, path):
    """Plot train (and validation) accuracy per epoch and save it as an image."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], [a * 100 for a in history["train_accuracy"]],
            marker="o", label="Train accuracy")
    if history["val_accuracy"]:
        ax.plot(history["epoch"], [a * 100 for a in history["val_accuracy"]],
                marker="o", label="Validation accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Cats vs Dogs accuracy per epoch")
    ax.xaxis.get_major_locator().set_params(integer=True)  # whole-number epochs only
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)  # free memory; we redraw every epoch


def augment(x):                       # x: (B, 3, S, S)
    B, S = x.size(0), x.size(3)
    pad = S // 8

    # 1. Flip: one coin per image
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)   # flip(3) = reverse the width axis

    # 2. Crop: pad, then a random offset (0..2*pad) per image
    padded = F.pad(x, (pad, pad, pad, pad))
    i = torch.randint(0, 2 * pad + 1, (B,), device=x.device)   # top
    j = torch.randint(0, 2 * pad + 1, (B,), device=x.device)   # left
    ar = torch.arange(S, device=x.device)
    rows = (i[:, None] + ar)[:, None, :, None]       # (B,1,S,1)
    cols = (j[:, None] + ar)[:, None, None, :]       # (B,1,1,S)
    b = torch.arange(B, device=x.device)[:, None, None, None]
    c = torch.arange(3, device=x.device)[None, :, None, None]
    return padded[b, c, rows, cols]                  # (B,3,S,S)



def create_experiment_folder(config: Config) -> Path:
    '''
    Create the folder where one experiment's outputs are saved (model weights, accuracy plot, config).

    The folder is created inside args.output_dir and is named
    "<YYYY-MM-DD_HH_MM_SS> <args.experiment>", e.g. "2026-12-05_14_30_12 augment".

    Args:
        config: Contains the arguments given to python script. 

    Returns:
        The path of the created experiment folder.
    '''
    if config.prepend_timestamp == True:
        experiment_name = datetime.now().strftime("%Y-%m-%d_%H_%M_%S") + " " + config.experiment
    else:
        experiment_name = config.experiment


    # Create experiment folder. Also make sure output directory exsts
    experiment_folder = Path(config.output_dir, experiment_name)
    experiment_folder.mkdir(parents=True, exist_ok=True)
    print(f"Experiment's directory: {experiment_folder}")

    return experiment_folder
    
    