"""Finds the files a training needs and downloads the ones that are missing."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time
from typing import Callable, List, NamedTuple, Optional
import urllib.error
import urllib.request

from rvc_trainer.events import TrainerError

APPLIO = "https://huggingface.co/IAHispano/Applio/resolve/main/Resources"


class Asset(NamedTuple):
    key: str
    path: str
    url: str
    size: int
    sha256: str


ASSETS = {
    a.key: a
    for a in (
        Asset("embedder", "embedders/contentvec/pytorch_model.bin", f"{APPLIO}/embedders/contentvec/pytorch_model.bin", 378342945,
              "d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e"),
        Asset("pitch", "predictors/rmvpe.pt", f"{APPLIO}/predictors/rmvpe.pt", 181184272,
              "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"),
    )
}


class ModelStore:
    def __init__(self, folder: str, bases: str = ""):
        self.folder = Path(folder).expanduser().resolve()
        self.bases = Path(bases).expanduser().resolve() if bases else self.folder / "pretrained"

    def path(self, key: str) -> Path:
        return self.folder / ASSETS[key].path

    def present(self, key: str) -> bool:
        p = self.path(key)
        return p.is_file() and p.stat().st_size == ASSETS[key].size

    def missing(self) -> List[Asset]:
        return [a for a in ASSETS.values() if not self.present(a.key)]

    def fetch(self, key: str, progress: Optional[Callable[[int, int], None]] = None) -> str:
        asset, dest = ASSETS[key], self.path(key)
        if self.present(key):
            return str(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        error: Exception | None = None
        for attempt in range(4):
            try:
                self._download(asset, part, progress)
                h = hashlib.sha256()
                with part.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                if h.hexdigest() != asset.sha256:
                    part.unlink(missing_ok=True)
                    raise RuntimeError("the file arrived damaged")
                os.replace(part, dest)
                return str(dest)
            except (OSError, RuntimeError) as exc:
                error = exc
                time.sleep(min(8, 2**attempt))
        raise TrainerError("download_failed", f"Could not download {asset.url}: {error}")

    @staticmethod
    def _download(asset: Asset, part: Path, progress) -> None:
        have = part.stat().st_size if part.is_file() else 0
        headers = {"User-Agent": "rvc-trainer", **({"Range": f"bytes={have}-"} if have else {})}
        try:
            resp = urllib.request.urlopen(urllib.request.Request(asset.url, headers=headers), timeout=60)
        except urllib.error.HTTPError as exc:
            # 416 means the part file already holds everything
            if exc.code == 416:
                return
            raise
        with resp:
            if resp.status != 206:
                have = 0
            total = have + int(resp.headers.get("Content-Length") or 0)
            with part.open("ab" if have else "wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
                    have += len(chunk)
                    if progress:
                        progress(have, total)
            if total and have < total:
                raise ConnectionError("the connection dropped")
