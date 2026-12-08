"""Download and verify the pinned HumanEval files."""

from __future__ import annotations

import hashlib
import tomllib
import urllib.request
from collections.abc import Callable
from pathlib import Path


class DownloadError(RuntimeError):
    """A pinned file could not be downloaded or verified."""


def verify_file(path: Path, expected_bytes: int, expected_sha256: str) -> None:
    """Check a downloaded file's size and SHA-256."""
    if path.stat().st_size != expected_bytes:
        raise DownloadError(f"size mismatch for {path.name}")

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise DownloadError(f"SHA-256 mismatch for {path.name}")


def download_sources(
    sources: Path,
    destination: Path,
    download: Callable[[str, Path], None] | None = None,
) -> list[Path]:
    """Download and verify all pinned data files, reusing existing valid files."""
    with sources.open("rb") as file:
        config = tomllib.load(file)

    entries = config["humanevalplus"]["files"] + [config["shared_run"]]

    if download is None:
        def download(url: str, path: Path) -> None:
            urllib.request.urlretrieve(url, path)  # noqa: S310 - URL checked above.

    destination.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for entry in entries:
        name = str(entry["file"])
        path = destination / name
        url = str(entry["url"])
        expected_bytes = int(entry["bytes"])
        expected_sha256 = str(entry["sha256"])
        if not url.startswith("https://"):
            raise DownloadError(f"source URL must use HTTPS: {name}")

        if path.exists():
            try:
                verify_file(path, expected_bytes, expected_sha256)
                continue
            except DownloadError:
                path.unlink()

        download(url, path)
        verify_file(path, expected_bytes, expected_sha256)
        downloaded.append(path)

    return downloaded
