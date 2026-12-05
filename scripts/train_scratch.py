"""Train randomly initialized ResNet-50 on the development training partition."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.trainer import training_main

if __name__ == "__main__":
    training_main("scratch", "configs/revised_downstream.yaml")
