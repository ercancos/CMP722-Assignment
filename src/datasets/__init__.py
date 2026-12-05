"""COCO 2014 image-level classification and label-free datasets."""

from .coco_multilabel import COCOMultiLabelDataset, COCOImageDataset

__all__ = ["COCOMultiLabelDataset", "COCOImageDataset"]
