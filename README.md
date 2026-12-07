# Figure reproduction package

This directory contains the processed data and standalone plotting scripts used
to reproduce the following paper figures:

- `combined_flux_fillfrac_final.pdf`
- `potental_plot2.png` (the historical filename is retained)

The scripts use only relative paths and do not depend on files elsewhere on the
author's computer.

## Contents

- `data/simulation_flux_results.csv` — barrier heights, simulated fluxes and
  standard errors for Rb and the twelve CaF hyperfine states.
- `data/potential_slices_paper_07_11.npz` — the central axial slice used in
  `potental_plot2`. It is extracted without interpolation from the original
  three-dimensional potential array.
- `code/plot_combined_flux_fillfrac.py` — reproduces the combined flux and
  repeated-loading filling-fraction figure.
- `code/plot_potential.py` — reproduces the potential surface and angular
  barrier-height figure.
- `figure_style.mplstyle` — local Matplotlib style used by both scripts.

## Running the scripts

Create an environment containing the packages in `requirements.txt`, then run
the scripts from any working directory:

```bash
python code/plot_combined_flux_fillfrac.py
python code/plot_potential.py
```

By default, output figures are written to `outputs/`. Alternative input and
output paths can be supplied with the command-line options shown by `--help`.

## Data conventions

The potential data are stored in millikelvin, with both spatial axes stored in
microns. Only the central axial slice is included because this is the only part
of the original 501 x 501 x 501 array used to construct `potental_plot2`.

