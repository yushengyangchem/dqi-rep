#!/usr/bin/env python3
"""Compile the manuscript to output/pdf/DQI-REP.pdf."""

from pathlib import Path
from subprocess import CalledProcessError, run
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"


def compile_paper(build_dir):
    """Run LaTeX and BibTeX in a fresh build directory."""
    try:
        run(
            [
                "latexmk",
                "-pdf",
                "-bibtex",
                "-recorder",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-file-line-error",
                f"-outdir={build_dir}",
                "main.tex",
            ],
            cwd=ROOT,
            check=True,
        )
    except FileNotFoundError:
        raise SystemExit(
            "latexmk is required. Run nix-shell or install TeX Live."
        ) from None
    except CalledProcessError as error:
        raise SystemExit(error.returncode) from None


def main():
    destination = OUTPUT / "pdf" / "DQI-REP.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".latex-", dir=OUTPUT) as temporary:
        build_dir = Path(temporary)
        compile_paper(build_dir)
        (build_dir / "main.pdf").replace(destination)
    print(f"PDF written to {destination}")


if __name__ == "__main__":
    main()
