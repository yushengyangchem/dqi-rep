# DQI-REP research data

This archive accompanies _Syndrome Representation Selection for Bit-Flipping
in Decoded Quantum Interferometry_ by Yusheng Yang and Xuhong Song.

[arXiv:2612.21421](https://arxiv.org/abs/2612.21421) · [PDF](https://arxiv.org/pdf/2612.21421)

## Contents

The archive contains `results/`, with the per-instance records, validation
samples, summaries, calibration data, seeds, targets, row operations, and
circuit examples used for the manuscript.

## Reproduce the analysis

Get the Python and C++ analysis code from the
[DQI-REP GitHub repository](https://github.com/yushengyangchem/dqi-rep).
Extract the archive at the repository root and run these commands from there
with Python 3.12 or later:

```sh
python3 experiments/verify.py
python3 experiments/verify_moments.py
python3 experiments/summarize_measurements.py
python3 experiments/summarize_multistep.py
python3 experiments/make_figures.py
python3 experiments/summarize_diagnostics.py
```

On Linux, the industrial min-sum validation summary can be regenerated with:

```sh
mkdir -p build
c++ -O3 -std=c++17 -fPIC -shared experiments/minsum.cpp -o build/minsum.so
python3 experiments/summarize_industrial.py
```

The scripts write regenerated tables and summaries into `sections/`,
`figures/`, and `results/`. Building the PDF requires TeX Live with
pdfLaTeX, BibTeX, latexmk, TikZ, and orcidlink:

```sh
latexmk -pdf -halt-on-error main.tex
```

The 50,000-clause reference instance is cited in the paper and is available
from the original DQI data release. This archive includes the scan results
used in the paper.
