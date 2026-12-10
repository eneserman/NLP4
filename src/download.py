"""Download the raw data exactly as published and keep the files we use.

Usage: python -m src.download
The downloaded files are also committed, so this script documents provenance
and lets anyone verify the committed bytes against SHA256SUMS.
"""

from __future__ import annotations

import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path

import requests

from src.common import RAW, sha256_file

NLLB_URL = "https://storage.googleapis.com/allennlp-data-bucket/nllb/prs_Arab-pbt_Arab.gz"
TICO_URL = "https://tico-19.github.io/data/tico19-testset.zip"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"

FLORES_LANGUAGES = ("eng_Latn", "prs_Arab", "pbt_Arab")


def fetch(url: str, target: Path) -> None:
    with requests.get(url, stream=True, timeout=600) as response:
        response.raise_for_status()
        with open(target, "wb") as handle:
            for block in response.iter_content(chunk_size=1 << 20):
                handle.write(block)


def download_nllb() -> None:
    target = RAW / "nllb_mined" / "prs_Arab-pbt_Arab.tsv.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    fetch(NLLB_URL, target)


def download_tico(workdir: Path) -> None:
    """Keep the English-Dari and English-Pashto dev/test TSV files."""
    archive = workdir / "tico.zip"
    fetch(TICO_URL, archive)
    target = RAW / "tico19"
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        wanted = [
            name
            for name in bundle.namelist()
            if name.endswith(".tsv")
            and Path(name).name.split(".")[-2] in ("en-prs", "en-ps")
            and not Path(name).name.startswith("._")
        ]
        for name in wanted:
            parts = Path(name).parts
            split = "dev" if "dev" in parts else "test"
            (target / split).mkdir(exist_ok=True)
            (target / split / Path(name).name).write_bytes(bundle.read(name))


def download_flores(workdir: Path) -> None:
    """Keep the Dari, Pashto and English dev/devtest files."""
    archive = workdir / "flores.tar.gz"
    fetch(FLORES_URL, archive)
    target = RAW / "flores200"
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            name = Path(member.name).name
            language, _, split = name.partition(".")
            is_wanted = language in FLORES_LANGUAGES and split in ("dev", "devtest")
            is_license = name in ("README", "LICENSE")
            if not member.isfile() or not (is_wanted or is_license):
                continue
            source = bundle.extractfile(member)
            assert source is not None
            with open(target / name, "wb") as handle:
                shutil.copyfileobj(source, handle)


def write_checksums() -> None:
    files = sorted(p for p in RAW.rglob("*") if p.is_file() and p.name not in ("SHA256SUMS", "SOURCES.md"))
    lines = [f"{sha256_file(p)}  {p.relative_to(RAW).as_posix()}" for p in files]
    (RAW / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        download_nllb()
        download_tico(workdir)
        download_flores(workdir)
    write_checksums()


if __name__ == "__main__":
    main()
