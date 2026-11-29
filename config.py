import os
import torch

IS_KAGGLE = os.path.exists("/kaggle/working")

CONFIG = {
    "seed": 42,
    "batch_size": 16,
    "learning_rate": 1e-3,
    "epochs": 5,
    "sanity_check": True,  # True = run test at the fisrt bath
    "sanity_steps": 150,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "data_dir": "/kaggle/input/dataset" if IS_KAGGLE else "./data",
    "output_dir": "/kaggle/working/outputs" if IS_KAGGLE else "./outputs",
    "checkpoint_dir": "/kaggle/working/checkpoints" if IS_KAGGLE else "./checkpoints",
}

os.makedirs(CONFIG["output_dir"], exist_ok=True)
os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)