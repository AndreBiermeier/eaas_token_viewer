"""Download only the pinned dataset and shared run, verifying each file."""

import hashlib
from pathlib import Path

import pytest

from token_viewer.humaneval.download import DownloadError, download_sources


def test_downloads_required_files_and_reuses_verified_files(tmp_path: Path) -> None:
    payloads: dict[str, bytes] = {
        "dataset.jsonl.gz": b"dataset",
        "shared.zip": b"shared run",
    }
    sources: Path = tmp_path / "sources.toml"
    records: list[str] = []
    for name, payload in payloads.items():
        section = (
            "[[humanevalplus.files]]"
            if name.startswith("dataset")
            else "[shared_run]"
        )
        checksum = hashlib.sha256(payload).hexdigest()
        records.append(
            f'{section}\nfile = "{name}"\nurl = "https://example.test/{name}"\n'
            f"bytes = {len(payload)}\nsha256 = \"{checksum}\""
        )
    records.append(
        '[[more_runs]]\nfile = "later.zip"\nurl = "https://example.test/later.zip"'
    )
    sources.write_text(
        "[humanevalplus]\n" + "\n\n".join(records),
        encoding="utf-8",
    )
    destination: Path = tmp_path / "downloads"
    calls: list[str] = []

    def fake_download(url: str, path: Path) -> None:
        calls.append(url)
        path.write_bytes(payloads[path.name])

    downloaded: list[Path] = download_sources(sources, destination, fake_download)
    assert {path.name for path in downloaded} == set(payloads)
    assert len(calls) == len(payloads)
    assert download_sources(sources, destination, fake_download) == []
    assert len(calls) == len(payloads)


def test_rejects_a_download_with_the_wrong_checksum(tmp_path: Path) -> None:
    sources: Path = tmp_path / "sources.toml"
    sources.write_text(
        '[humanevalplus]\n[[humanevalplus.files]]\n'
        'file = "dataset.gz"\nurl = "https://example.test/dataset.gz"\n'
        'bytes = 3\nsha256 = "wrong"\n\n[shared_run]\n'
        'file = "run.zip"\nurl = "https://example.test/run.zip"\n'
        'bytes = 3\nsha256 = "wrong"',
        encoding="utf-8",
    )

    def fake_download(url: str, path: Path) -> None:
        path.write_bytes(b"bad")

    with pytest.raises(DownloadError, match="SHA-256 mismatch"):
        download_sources(sources, tmp_path / "downloads", fake_download)
