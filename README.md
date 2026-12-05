# Parallax

A comparison of supervised training, SimCLR self-supervised pretraining, and ImageNet fine-tuning using ResNet-50 on MS COCO 2014 for 80-class image-level multi-label classification.

## Installation

Tested on Windows x64 with Python 3.11.9, PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130, and an NVIDIA CUDA GPU. CUDA is required for training and evaluation.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_environment.py
```

## Dataset

Download and extract MS COCO 2014 (`train2014`, `val2014`, and instance annotations), then generate the deterministic seed-42 split (`74,505` development training, `8,278` internal validation, and `40,504` held-out images) and the label-free `train_images.json` manifest used by SimCLR:

```powershell
.\.venv\Scripts\python.exe scripts/download_coco.py --dry-run
.\.venv\Scripts\python.exe scripts/download_coco.py
.\.venv\Scripts\python.exe scripts/prepare_dataset.py --seed 42
```

## Training

All three downstream classifiers share `configs/classification.yaml` (30 epochs, batch size 16, `224 x 224` whole-image resizing, AdamW, FP16 mixed precision, seed 42).

SimCLR pretraining uses `configs/simclr_pretraining.yaml` (100-epoch cosine schedule, batch size 16, seed 42). Passing `--stop-after-epoch 50` reproduces the 50-epoch truncation on that 100-epoch cosine trajectory, and `scripts/export_encoder.py` verifies the completed epoch and scheduler horizon before extracting the ResNet-50 backbone without the projection head.

For ImageNet fine-tuning, `scripts/finetune_pretrained.py` downloads TorchVision's official `IMAGENET1K_V2` ResNet-50 weights into `checkpoints/torchvision_cache/` on first run.

```powershell
.\.venv\Scripts\python.exe scripts/train_scratch.py --config configs/classification.yaml --run-name scratch
.\.venv\Scripts\python.exe scripts/pretrain_simclr.py --config configs/simclr_pretraining.yaml --run-name simclr_pretraining --stop-after-epoch 50
.\.venv\Scripts\python.exe scripts/export_encoder.py --checkpoint checkpoints/simclr_pretraining/last.pt --output checkpoints/simclr_encoder.pt --expected-epoch 50 --scheduler-horizon 100
.\.venv\Scripts\python.exe scripts/finetune_ssl.py --config configs/classification.yaml --run-name simclr_finetuning --encoder checkpoints/simclr_encoder.pt
.\.venv\Scripts\python.exe scripts/finetune_pretrained.py --config configs/classification.yaml --run-name imagenet_finetuning
```

## Evaluation

Checkpoints (`best.pt`) are selected during training by highest internal-validation image-level classification mAP (with earliest epoch on ties). Held-out evaluation on `val2014` runs in float32 without autocasting using a fixed F1 threshold of `0.5`.

Run model-selection verification with `internal_val`, then set `$split = "heldout"` only for final evaluation after checkpoint selection:

```powershell
$split = "internal_val"
foreach ($run in "scratch", "simclr_finetuning", "imagenet_finetuning") {
    .\.venv\Scripts\python.exe scripts/evaluate.py --checkpoint "checkpoints/$run/best.pt" --split $split --batch-size 16 --num-workers 2 --output-prefix "outputs/evaluation/$split/$run"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $run" }
}
.\.venv\Scripts\python.exe scripts/compare_results.py "outputs/evaluation/$split/scratch.json" "outputs/evaluation/$split/simclr_finetuning.json" "outputs/evaluation/$split/imagenet_finetuning.json" --output-dir "outputs/evaluation/$split/figures"
```

## References

- Lin et al. (2014). Microsoft COCO: Common Objects in Context. ECCV. https://doi.org/10.1007/978-3-319-10602-1_48
- He et al. (2016). Deep Residual Learning for Image Recognition. CVPR. https://doi.org/10.1109/CVPR.2016.90
- Chen et al. (2020). A Simple Framework for Contrastive Learning of Visual Representations. ICML. https://proceedings.mlr.press/v119/chen20j.html
- Deng et al. (2009). ImageNet: A Large-Scale Hierarchical Image Database. CVPR. https://doi.org/10.1109/CVPR.2009.5206848
