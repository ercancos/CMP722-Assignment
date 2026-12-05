"""Fine-tune official TorchVision ImageNet ResNet-50 weights."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.trainer import training_main

if __name__ == "__main__":
    training_main("imagenet_finetune", "configs/revised_downstream.yaml")
