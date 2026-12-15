#!/usr/bin/env python3
"""Compile and package the manuscript for arXiv."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from build_pdf import OUTPUT, ROOT, compile_paper


def manuscript_inputs(build_dir):
    """Find project files read by TeX, including nested figures and tables."""
    # BibTeX reads the database separately from the files recorded by TeX.
    sources = {ROOT / "main.tex", ROOT / "references.bib"}
    for line in (build_dir / "main.fls").read_text().splitlines():
        if line.startswith("INPUT "):
            path = (ROOT / line.removeprefix("INPUT ")).resolve()
            if path.is_relative_to(ROOT) and not path.is_relative_to(OUTPUT):
                sources.add(path)
    return sorted(sources)


def main():
    destination = OUTPUT / "DQI-REP-arXiv.zip"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".latex-", dir=OUTPUT) as temporary:
        build_dir = Path(temporary)
        compile_paper(build_dir)
        archive_path = build_dir / destination.name
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for source in manuscript_inputs(build_dir):
                archive.write(source, source.relative_to(ROOT).as_posix())
            archive.write(build_dir / "main.bbl", "main.bbl")
        archive_path.replace(destination)
    print(f"arXiv archive written to {destination}")


if __name__ == "__main__":
    main()
