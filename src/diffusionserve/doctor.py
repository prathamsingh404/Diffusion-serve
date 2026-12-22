import platform
import shutil
import subprocess
from importlib.metadata import PackageNotFoundError, version

import psutil
import torch


def command(*args):
    if shutil.which(args[0]):
        try:
            return subprocess.check_output(
                args, text=True, stderr=subprocess.STDOUT, timeout=10
            ).strip()
        except (OSError, subprocess.SubprocessError) as e:
            return str(e)


def doctor():
    packages = {}
    for name in [
        "transformers",
        "triton",
        "triton-windows",
        "flash-attn",
        "xformers",
        "nvidia-ml-py",
        "safetensors",
    ]:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    info = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "runtime": torch.version.cuda,
        "cuda": torch.cuda.is_available(),
        "packages": packages,
        "model_api_match": packages["transformers"] == "5.27.1",
        "ram": psutil.virtual_memory().total,
        "available_ram": psutil.virtual_memory().available,
        "disk_free": shutil.disk_usage(".").free,
        "nvcc": command("nvcc", "--version"),
        "compilers": [c for c in ["cl", "gcc", "clang"] if shutil.which(c)],
        "smi": command(
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.used,power.limit",
            "--format=csv",
        ),
    }
    if info["cuda"]:
        cuda = torch.cuda
        cap = cuda.get_device_capability()
        free, total = cuda.mem_get_info()
        info.update(
            device=cuda.get_device_name(),
            capability=cap,
            architectures=cuda.get_arch_list(),
            native=f"sm_{cap[0]}{cap[1]}" in cuda.get_arch_list(),
            free=free,
            total=total,
        )
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            try:
                x = torch.ones((32, 32), dtype=dtype, device="cuda")
                info[str(dtype)] = (x @ x).eq(32).all().item()
            except RuntimeError as e:
                info[str(dtype)] = str(e)
        from torch.nn.attention import SDPBackend, sdpa_kernel

        x = torch.ones((1, 2, 32, 64), device="cuda", dtype=torch.float16)
        for backend in [
            SDPBackend.MATH,
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
        ]:
            try:
                with sdpa_kernel(backend):
                    info[str(backend)] = (
                        torch.nn.functional.scaled_dot_product_attention(x, x, x)
                        .eq(1)
                        .all()
                        .item()
                    )
            except RuntimeError as e:
                info[str(backend)] = str(e)
    return info
