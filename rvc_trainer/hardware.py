"""What the graphics card can do, how much memory is free, and what fits in it."""

from __future__ import annotations

import os
import shutil
import sys
from typing import List

# same card numbers as nvidia-smi, has to be set before cuda starts
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import torch  # noqa: E402

from rvc_trainer.events import TrainerError  # noqa: E402

MB = 1024 * 1024
# a 6 GB card reports a little under 6144 MB
MIN_TOTAL_MB = 5800
PRECISIONS = ("bf16", "fp16", "fp32")


def precisions(index: int) -> List[str]:
    """Usable precisions, the best one first."""
    p = torch.cuda.get_device_properties(index)
    if p.major >= 8:
        return ["bf16", "fp16", "fp32"]
    # torch says yes to bf16 on older cards too, but emulates it slowly. GTX 16 cards give NaN in fp16
    if p.major == 7 and "GTX 16" not in p.name:
        return ["fp16", "fp32"]
    return ["fp32"]


def supported_by_torch(index: int) -> bool:
    p = torch.cuda.get_device_properties(index)
    archs = [int(a[3:]) for a in torch.cuda.get_arch_list() if a.startswith("sm_") and a[3:].isdigit()]
    here = p.major * 10 + p.minor
    return any(a // 10 == p.major and a <= here for a in archs)


def card_info(index: int) -> dict:
    p = torch.cuda.get_device_properties(index)
    ok = supported_by_torch(index)
    free = torch.cuda.mem_get_info(index)[0] if ok else 0
    total = p.total_memory // MB
    modes = precisions(index)
    return {
        "index": index, "name": p.name, "total_mb": total, "free_mb": free // MB,
        "precisions": modes, "precision": modes[0], "supported_by_this_install": ok,
        "meets_minimum": ok and total >= MIN_TOTAL_MB,
    }


def cards() -> List[dict]:
    if not torch.cuda.is_available():
        return []
    return [card_info(i) for i in range(torch.cuda.device_count())]


def pick_card(wanted: int | None, ignore_minimum: bool) -> dict:
    found = cards()
    if not found:
        raise TrainerError("no_gpu", "No NVIDIA graphics card was found, or its driver is too old for this install.")
    if wanted is not None:
        if not 0 <= wanted < len(found):
            raise TrainerError("bad_arguments", f"There is no card number {wanted}, this computer has {len(found)}.")
        card = found[wanted]
    else:
        usable = [c for c in found if c["supported_by_this_install"]] or found
        card = max(usable, key=lambda c: c["free_mb"])
    if not card["supported_by_this_install"]:
        raise TrainerError(
            "gpu_not_supported",
            f"This install does not support the {card['name']}. Install again with the other CUDA option (cu126 covers "
            "older cards, cu130 the newest ones).",
        )
    if not card["meets_minimum"] and not ignore_minimum:
        raise TrainerError(
            "gpu_too_small",
            f"The {card['name']} has {card['total_mb'] / 1024:.1f} GB of memory and training needs a card with 6 GB. "
            "You can turn on the option to ignore this and try anyway.",
        )
    return card


def check_report(models, work: str | None) -> dict:
    missing = models.missing()
    found = cards()
    problems = []
    if not found:
        problems.append({"code": "no_gpu", "message": "No usable NVIDIA graphics card was found."})
    elif not any(c["meets_minimum"] for c in found):
        code = "gpu_too_small" if any(c["supported_by_this_install"] for c in found) else "gpu_not_supported"
        problems.append({"code": code, "message": "No card here meets the 6 GB minimum with this install."})
    folder = os.path.abspath(work or str(models.folder))
    while not os.path.isdir(folder) and os.path.dirname(folder) != folder:
        folder = os.path.dirname(folder)
    return {
        "ok": not problems,
        "problems": problems,
        "cards": found,
        "recommended_card": max(found, key=lambda c: (c["meets_minimum"], c["free_mb"]))["index"] if found else None,
        "minimum_memory_mb": MIN_TOTAL_MB,
        "downloads": [{"name": a.key, "file": a.path, "url": a.url, "bytes": a.size} for a in missing],
        "download_bytes": sum(a.size for a in missing),
        "models_folder": str(models.folder),
        "free_disk_mb": shutil.disk_usage(folder).free // MB,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
