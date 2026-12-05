"""Diagnose the selected interpreter and execute real CUDA work; never fall back."""
import json
import platform
import sys
from pathlib import Path


def check():
    result = {"python": sys.version, "interpreter": sys.executable, "os": platform.platform()}
    try:
        import torch
        import torchvision
        result.update(torch=torch.__version__, torchvision=torchvision.__version__,
                      cuda_runtime=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Install a supported CUDA wheel and check the NVIDIA driver.")
        props = torch.cuda.get_device_properties(0)
        result.update(gpu=props.name, vram_gib=props.total_memory / 1024**3,
                      compute_capability=list(torch.cuda.get_device_capability(0)),
                      compiled_architectures=torch.cuda.get_arch_list())
        a = torch.randn(256, 256, device="cuda", requires_grad=True)
        value = (a @ a.T).square().mean()
        value.backward()
        torch.cuda.synchronize()
        if not torch.isfinite(value) or not torch.isfinite(a.grad).all():
            raise RuntimeError("CUDA operation produced nonfinite values")
        result["cuda_operation"] = "PASS: matrix multiplication and backward"
        result["success"] = True
    except Exception as exc:
        result.update(success=False, error=str(exc), cuda_operation="FAIL")
    print(json.dumps(result, indent=2))
    output = Path(__file__).resolve().parents[1] / "outputs/logs/environment.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result["success"]


if __name__ == "__main__":
    sys.exit(0 if check() else 1)
