"""Safe, hash-verified extraction of tokenizer wheels into isolated directories.

Both RTF wheels ship the same top-level ``rtf`` package. They are therefore
loaded sequentially in isolated module namespaces: purging ``rtf*`` before and
after each extraction. An extracted wheel is never left on ``sys.path`` after
its adapter is closed.
"""
from __future__ import annotations

import hashlib
import importlib
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from tbaf_common.errors import AdapterLoadError, HashMismatchError
from tbaf_common.hashing import sha256_file

CHUNK = 1024 * 1024


def _is_safe_member(name: str) -> bool:
    path = Path(name)
    if path.is_absolute():
        return False
    return ".." not in path.parts


class WheelEnvironment:
    def __init__(self, wheel_path: Path, package: str, expected_sha256: str) -> None:
        self.wheel_path = Path(wheel_path)
        self.package = package
        self.expected_sha256 = expected_sha256
        self.temp_dir: Path | None = None
        self.module: Any = None
        self._member_hashes: dict[str, str] | None = None

    def verify(self) -> dict[str, Any]:
        if not self.wheel_path.exists():
            raise AdapterLoadError(f"wheel not found: {self.wheel_path}")
        actual = sha256_file(self.wheel_path)
        if actual != self.expected_sha256:
            raise HashMismatchError(
                f"wheel hash mismatch for {self.wheel_path.name}: expected {self.expected_sha256}, got {actual}"
            )
        return {
            "path": str(self.wheel_path),
            "bytes": self.wheel_path.stat().st_size,
            "sha256": actual,
            "hash_status": "MATCH",
        }

    def member_hashes(self) -> dict[str, str]:
        if self._member_hashes is None:
            hashes: dict[str, str] = {}
            with zipfile.ZipFile(self.wheel_path) as archive:
                for name in archive.namelist():
                    if name.endswith("/"):
                        continue
                    digest = hashlib.sha256()
                    with archive.open(name) as handle:
                        for chunk in iter(lambda: handle.read(CHUNK), b""):
                            digest.update(chunk)
                    hashes[name] = digest.hexdigest()
            self._member_hashes = hashes
        return dict(self._member_hashes)

    def _purge(self) -> None:
        prefix = self.package + "."
        for name in [key for key in sys.modules if key == self.package or key.startswith(prefix)]:
            del sys.modules[name]
        importlib.invalidate_caches()

    def __enter__(self) -> Any:
        self.verify()
        self.temp_dir = Path(tempfile.mkdtemp(prefix=f"tbaf_{self.package}_"))
        try:
            with zipfile.ZipFile(self.wheel_path) as archive:
                for name in archive.namelist():
                    if not _is_safe_member(name):
                        raise AdapterLoadError(f"unsafe wheel member: {name!r}")
                archive.extractall(self.temp_dir)
            self._purge()
            sys.path.insert(0, str(self.temp_dir))
            self.module = importlib.import_module(self.package)
            origin = Path(getattr(self.module, "__file__", "")).resolve()
            if self.temp_dir.resolve() not in origin.parents:
                raise AdapterLoadError(
                    f"import origin escaped the isolated extraction directory: {origin}"
                )
            return self.module
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._purge()
        if self.temp_dir is not None:
            try:
                sys.path.remove(str(self.temp_dir))
            except ValueError:
                pass
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            self.temp_dir = None
        self.module = None
        return False
