"""Pretrain ResNet-50 using two views, without category labels."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.trainer import training_main

if __name__ == "__main__":
    training_main("simclr", "configs/revised_simclr.yaml")
