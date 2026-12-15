#!/usr/bin/env python3
"""Build a Zenodo archive containing only the results directory."""

from os import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
DESTINATION = OUTPUT / "DQI-REP-zenodo.zip"


def package_files():
    files = {
        path.relative_to(ROOT).as_posix(): path
        for path in sorted((ROOT / "results").rglob("*"))
        if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts
    }
    if not files:
        raise SystemExit("No files were found in results/.")
    return files


def write_archive(archive_path, files):
    with ZipFile(
        archive_path, "w", compression=ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for name, path in sorted(files.items()):
            entry = ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            archive.writestr(
                entry, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9
            )


def verify_archive(archive_path, files):
    with ZipFile(archive_path) as archive:
        damaged = archive.testzip()
        if damaged:
            raise SystemExit(f"Archive verification failed at {damaged}")
        members = set(archive.namelist())
        expected = set(files)
        if members != expected:
            missing = sorted(expected - members)
            extra = sorted(members - expected)
            raise SystemExit(
                f"Archive members differ. Missing: {missing}. Extra: {extra}."
            )

        for name, path in files.items():
            if archive.read(name) != path.read_bytes():
                raise SystemExit(f"Archive content verification failed for {name}")


def main():
    files = package_files()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".zenodo-", dir=OUTPUT) as temporary:
        archive_path = Path(temporary) / DESTINATION.name
        write_archive(archive_path, files)
        verify_archive(archive_path, files)
        replace(archive_path, DESTINATION)

    size_mb = DESTINATION.stat().st_size / (1024 * 1024)
    print(f"Zenodo archive written to {DESTINATION}")
    print(f"Included {len(files)} result files. Archive size: {size_mb:.2f} MiB.")


if __name__ == "__main__":
    main()
