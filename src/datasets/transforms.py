"""Configurable downstream preprocessing and independent SimCLR views."""

from collections.abc import Mapping
import math
from numbers import Real

from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _supervised_settings(image_size, crop_scale, preprocessing):
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
        raise ValueError("image_size must be a positive integer")
    if preprocessing is not None and not isinstance(preprocessing, Mapping):
        raise ValueError("preprocessing must be a mapping or null")
    settings = {
        "policy": "legacy_crop",
        "antialias": True,
        "interpolation": "bilinear",
        "horizontal_flip_probability": 0.5,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
    }
    unsupported = set(preprocessing or {}) - settings.keys()
    if unsupported:
        raise ValueError(f"Unsupported preprocessing keys: {sorted(unsupported)}")
    settings.update(preprocessing or {})
    if settings["policy"] not in ("whole_image", "legacy_crop"):
        raise ValueError("preprocessing policy must be whole_image or legacy_crop")
    if not isinstance(settings["antialias"], bool):
        raise ValueError("antialias must be true or false")
    if settings["interpolation"] != "bilinear":
        raise ValueError("Only bilinear preprocessing interpolation is supported")
    probability = settings["horizontal_flip_probability"]
    if (isinstance(probability, bool) or not isinstance(probability, Real)
            or not math.isfinite(probability) or not 0 <= probability <= 1):
        raise ValueError("horizontal_flip_probability must be between 0 and 1")
    settings["horizontal_flip_probability"] = float(probability)
    for key in ("mean", "std"):
        values = settings[key]
        if (not isinstance(values, (list, tuple)) or len(values) != 3
                or any(isinstance(value, bool) or not isinstance(value, Real)
                       or not math.isfinite(value) for value in values)
                or (key == "std" and any(value <= 0 for value in values))):
            raise ValueError(f"{key} must contain three finite values" +
                             (" greater than zero" if key == "std" else ""))
        settings[key] = tuple(float(value) for value in values)
    if (not isinstance(crop_scale, (list, tuple)) or len(crop_scale) != 2
            or any(isinstance(value, bool) or not isinstance(value, Real)
                   or not math.isfinite(value) for value in crop_scale)
            or not 0 < crop_scale[0] <= crop_scale[1]):
        raise ValueError("crop_scale must contain two positive ordered values")
    settings["crop_scale"] = tuple(float(value) for value in crop_scale)
    return settings


def supervised_transforms(image_size=224, train=False, crop_scale=(0.8, 1.0),
                          preprocessing=None):
    """Build downstream transforms; missing settings preserve historical crops.

    Whole-image resizing preserves the field of view while changing aspect ratio.
    Random horizontal flipping is applied only in training mode.
    """
    settings = _supervised_settings(image_size, crop_scale, preprocessing)
    resize_kwargs = {"interpolation": T.InterpolationMode.BILINEAR,
                     "antialias": settings["antialias"]}
    if settings["policy"] == "whole_image":
        spatial = [T.Resize((image_size, image_size), **resize_kwargs)]
    elif train:
        spatial = [T.RandomResizedCrop(image_size, scale=settings["crop_scale"],
                                      **resize_kwargs)]
    else:
        spatial = [T.Resize(round(image_size * 256 / 224), **resize_kwargs),
                   T.CenterCrop(image_size)]
    if train:
        spatial.append(T.RandomHorizontalFlip(p=settings["horizontal_flip_probability"]))
    return T.Compose(spatial + [T.ToTensor(), T.Normalize(settings["mean"], settings["std"])])


def transform_metadata(config, ssl=False):
    """Describe effective transforms without consuming augmentation randomness."""
    data = config["data"]
    image_size = int(data["image_size"])
    if ssl:
        crop_scale = [float(value) for value in data["crop_scale"]]
        kernel = max(3, (int(image_size * 0.1) // 2) * 2 + 1)
        steps = [
            {"name": "RandomResizedCrop", "size": [image_size, image_size],
             "scale": crop_scale, "ratio": [0.75, 4 / 3],
             "interpolation": "bilinear", "antialias": True},
            {"name": "RandomHorizontalFlip", "p": 0.5},
            {"name": "RandomApply", "p": 0.8, "transforms": [
                {"name": "ColorJitter", "brightness": [1 - 0.8, 1 + 0.8],
                 "contrast": [1 - 0.8, 1 + 0.8],
                 "saturation": [1 - 0.8, 1 + 0.8], "hue": [-0.2, 0.2],
                 "random_order": True}]},
            {"name": "RandomGrayscale", "p": 0.2},
            {"name": "RandomApply", "p": 0.5, "transforms": [
                {"name": "GaussianBlur", "kernel_size": [kernel, kernel],
                 "sigma": [0.1, 2.0]}]},
            {"name": "ToTensor", "dtype": "float32", "input_range": [0, 255],
             "output_range": [0.0, 1.0]},
            {"name": "Normalize", "mean": list(IMAGENET_MEAN),
             "std": list(IMAGENET_STD), "inplace": False},
        ]
        return {"schema_version": 1, "policy": "simclr", "image_mode": "RGB",
                "views": 2, "independent_view_draws": True,
                "training": steps, "evaluation": None}
    settings = _supervised_settings(image_size, data.get("crop_scale", (0.8, 1.0)),
                                    data.get("preprocessing"))
    interpolation = {"interpolation": settings["interpolation"],
                     "antialias": settings["antialias"]}
    if settings["policy"] == "whole_image":
        training = [{"name": "Resize", "size": [image_size, image_size],
                     "max_size": None, **interpolation}]
        evaluation = [{"name": "Resize", "size": [image_size, image_size],
                       "max_size": None, **interpolation}]
    else:
        training = [{"name": "RandomResizedCrop", "size": [image_size, image_size],
                     "scale": list(settings["crop_scale"]), "ratio": [0.75, 4 / 3],
                     **interpolation}]
        evaluation = [{"name": "Resize", "size": round(image_size * 256 / 224),
                       "max_size": None, **interpolation},
                      {"name": "CenterCrop", "size": [image_size, image_size]}]
    training.append({"name": "RandomHorizontalFlip",
                     "p": settings["horizontal_flip_probability"]})
    common = [{"name": "ToTensor", "dtype": "float32", "input_range": [0, 255],
               "output_range": [0.0, 1.0]},
              {"name": "Normalize", "mean": list(settings["mean"]),
               "std": list(settings["std"]), "inplace": False}]
    return {"schema_version": 1, "policy": settings["policy"], "image_mode": "RGB",
            "training": training + common, "evaluation": evaluation + common}


class TwoViews:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        return self.transform(image), self.transform(image)


def simclr_transforms(image_size=224, crop_scale=(0.5, 1.0)):
    # A gentler crop than original SimCLR mitigates object removal on multi-object COCO.
    kernel = max(3, (int(image_size * 0.1) // 2) * 2 + 1)
    augmentation = T.Compose([
        T.RandomResizedCrop(image_size, scale=tuple(crop_scale), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.RandomApply([T.GaussianBlur(kernel_size=kernel, sigma=(0.1, 2.0))], p=0.5),
        T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return TwoViews(augmentation)
