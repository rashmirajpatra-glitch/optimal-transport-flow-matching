"""Automatic hardware detection and conservative profile selection.

Detects CUDA/CPU, GPU name+memory, CPU cores, and system RAM at runtime, then picks
a device and scales batch size / profile conservatively. No H200/A100/T4 assumptions.
"""

from __future__ import annotations

import os
import platform

import torch


def detect_hardware() -> dict:
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": "cpu",
        "gpu_name": None,
        "gpu_total_mem_gb": None,
        "cpu_count": os.cpu_count(),
        "cpu_ram_gb": None,
    }
    try:
        info["cpu_ram_gb"] = round(_total_ram_gb(), 2)
    except Exception:
        info["cpu_ram_gb"] = None
    if info["cuda_available"]:
        info["device"] = "cuda"
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_total_mem_gb"] = round(props.total_memory / 1024 ** 3, 2)
        info["cuda_version"] = getattr(torch.version, "cuda", None)
    return info


def _total_ram_gb() -> float:
    if platform.system() == "Windows":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return stat.ullTotalPhys / 1024 ** 3
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024 ** 2
    except Exception:
        pass
    return 0.0


def select_device(prefer_gpu: bool = True) -> str:
    info = detect_hardware()
    if prefer_gpu and info["cuda_available"]:
        return "cuda"
    return "cpu"


def conservative_batch_size(device: str, base_gpu: int = 512, base_cpu: int = 256) -> int:
    """Conservative default batch size. OT assignment is done on CPU (smaller batches
    keep the O(n^3) Hungarian solver fast)."""
    if device == "cuda":
        try:
            free = torch.cuda.mem_get_info()[0] / 1024 ** 3
            total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            if total < 8:
                return base_gpu // 4
            if free < 4:
                return base_gpu // 2
            return base_gpu
        except Exception:
            return base_cpu
    return base_cpu


def resource_warnings(info: dict) -> list[str]:
    warns = []
    if not info["cuda_available"]:
        warns.append("CUDA unavailable: running on CPU. Expect slow training; use QUICK profile for validation.")
    if info["cpu_ram_gb"] is not None and info["cpu_ram_gb"] < 4:
        warns.append(f"Low system RAM ({info['cpu_ram_gb']} GB): reduce batch size for OT assignment.")
    if info["cuda_available"] and (info["gpu_total_mem_gb"] or 0) < 4:
        warns.append(
            f"Small GPU memory ({info['gpu_total_mem_gb']} GB): batch sizes will be reduced conservatively."
        )
    return warns


def print_hardware_report() -> dict:
    info = detect_hardware()
    print("=== Hardware report ===")
    for k, v in info.items():
        print(f"  {k}: {v}")
    for w in resource_warnings(info):
        print(f"  [WARN] {w}")
    return info


if __name__ == "__main__":
    print_hardware_report()
