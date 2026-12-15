# DQI-REP

Experiment code and LaTeX source for _Syndrome Representation Selection for Bit-Flipping in Decoded Quantum Interferometry_ by Yusheng Yang and Xuhong Song.

[arXiv:2612.21421](https://arxiv.org/abs/2612.21421) · [PDF](https://arxiv.org/pdf/2612.21421)

The experiments compare invertible row transformations of a binary parity-check matrix while keeping the number of syndrome qubits fixed. They measure how the choice of representation affects BP1 decoding, the DQI output distribution, and logical gate counts.

## Verify the implementation

Run these commands from the repository root with Python 3.12 or later. The Python checks use the standard library.

```sh
python3 experiments/verify.py
python3 experiments/verify_moments.py
```

The first script checks the coordinate transformation, the reversible circuit's workspace reset, and the two optimum-hit probabilities in the paper's four-vertex Max-Cut example. The second checks the moment estimators against exact enumeration.

## Reproduce the reported results

The [Zenodo archive](https://doi.org/10.5281/zenodo.25174095) contains `results/`, which includes the
complete experiment records, sampled instances, seeds, selected row
transformations, measurements, and OpenQASM examples. Extract the archive at
the repository root to regenerate the reported tables and figures.

To regenerate the detailed full-circuit and larger-instance tables, the selector comparisons in Appendix A, and the data for the four-vertex example and sparsity plot, run the following commands in order. The full-circuit efficiencies use exact Born probabilities from the saved circuit records. The last command prints the rank correlations and graph and decoder diagnostics.

```sh
python3 experiments/summarize_measurements.py
python3 experiments/summarize_multistep.py
python3 experiments/make_figures.py
python3 experiments/summarize_diagnostics.py
```

To reproduce the paired validation estimates and intervals in the automotive appendix on Linux, build the C++ min-sum decoder and run the industrial summary. The script writes `results/industrial_summary.csv` and the LaTeX rows for the automotive validation table.

```sh
mkdir -p build
c++ -O3 -std=c++17 -fPIC -shared experiments/minsum.cpp -o build/minsum.so
python3 experiments/summarize_industrial.py
```

The encoded automotive instances come from the synthetic integer program of Sabater et al. The import script records the upstream revision and input hashes. The 50,000-clause reference scan uses `m50000n31216.tsv` from the published `xortools.tar.gz` archive. [Automotive encoder at the revision used](https://github.com/BCG-X-Official/dqi/tree/8456eaddb0033fa703c169c19ff264b51ccd0711) · [DQI reference data on Zenodo](https://doi.org/10.5281/zenodo.16741169)

## Build the PDF and arXiv archive

From the repository root, run either script with Python 3.9 or later and
TeX Live with pdfLaTeX, BibTeX, latexmk, TikZ, and orcidlink.

```sh
./scripts/build_pdf.py      # output/pdf/DQI-REP.pdf
./scripts/build_arxiv.py    # output/DQI-REP-arXiv.zip
```

The archive script compiles the current sources to generate `main.bbl` and
collects the manuscript inputs with their directory structure intact.
Each script can run independently.

With Nix and `nixpkgs` available, enter the repository's build environment
with `nix-shell` before running either command.

## Prepare a Zenodo deposit

Run the packaging script from the repository root:

```sh
./scripts/package_zenodo.py
```

It creates `output/DQI-REP-zenodo.zip` with `results/` as the sole top-level
folder. The script verifies the archive contents before replacing the previous
ZIP. See [the deposit description](zenodo/README.md) for the dataset contents
and reproduction instructions.

## License

The MIT license covers the project's original software in `experiments/` and its software documentation. The manuscript and its figures follow the publication terms of the paper. External materials retain their upstream license terms. [Software license](LICENSE)
