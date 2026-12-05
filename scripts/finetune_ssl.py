"""Attach an 80-logit head to the SimCLR encoder and fine-tune all layers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.trainer import training_main

if __name__ == "__main__":
    training_main("ssl_finetune", "configs/revised_downstream.yaml")
