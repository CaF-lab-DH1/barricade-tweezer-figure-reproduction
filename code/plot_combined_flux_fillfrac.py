#!/usr/bin/env python3
"""Reproduce the combined flux and repeated-loading filling-fraction figure."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "simulation_flux_results.csv"
DEFAULT_OUTPUT = ROOT / "outputs" / "combined_flux_fillfrac_final.pdf"

errorbar_style = {
    "ecolor": "0.45",
    "elinewidth": 0.8,
    "capsize": 4,
    "capthick": 0.8,
    "barsabove": False,
}

def load_data(path: Path):
    grouped = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["species"], row["state"])
            grouped.setdefault(key, []).append(
                tuple(float(row[name]) for name in (
                    "barrier_height_mK", "mean_flux_per_s", "standard_error_per_s"
                ))
            )
    return {
        key: np.asarray(sorted(rows, key=lambda row: row[0]), dtype=float).T
        for key, rows in grouped.items()
    }


def suppression(barrier_mK, temperature_mK):
    x = np.clip(np.asarray(barrier_mK) / temperature_mK, 0.0, None)
    erfc = np.vectorize(math.erfc)
    return erfc(np.sqrt(x)) + 2.0 / np.sqrt(np.pi) * np.sqrt(x) * np.exp(-x)


def fit_suppression(barrier, flux, error, lower, upper):
    valid = np.isfinite(barrier) & np.isfinite(flux) & np.isfinite(error)
    valid &= (flux > 0.0) & (error > 0.0)
    barrier, flux, error = barrier[valid], flux[valid], error[valid]
    weights = 1.0 / error**2
    best = (np.inf, np.nan, np.nan)
    for temperature in np.logspace(np.log10(lower), np.log10(upper), 3000):
        shape = suppression(barrier, temperature)
        denominator = np.sum(weights * shape**2)
        if denominator <= 0.0 or not np.isfinite(denominator):
            continue
        amplitude = np.sum(weights * flux * shape) / denominator
        chi_squared = np.sum(weights * (flux - amplitude * shape) ** 2)
        if chi_squared < best[0]:
            best = chi_squared, amplitude, temperature
    return best[1], best[2]


def filling_fraction(flux, cycles, initial_loading, cycle_time_ms):
    flux = np.asarray(flux, dtype=float)
    safe_flux = np.where(flux > 0.0, flux, 1.0)
    lifetime_ms = 1000.0 / safe_flux
    survival = np.exp(-cycle_time_ms / lifetime_ms)
    reload_probability = initial_loading * (1.0 - survival) ** 2
    coefficient = survival - initial_loading + reload_probability
    denominator = 1.0 + initial_loading - survival - reload_probability
    result = initial_loading / denominator * (1.0 - coefficient**cycles)
    return np.where(flux > 0.0, result, np.nan)


def filling_error(flux, error, cycles, initial_loading, cycle_time_ms):
    step = 1.0e-4
    derivative = (
        filling_fraction(flux + step, cycles, initial_loading, cycle_time_ms)
        - filling_fraction(flux - step, cycles, initial_loading, cycle_time_ms)
    ) / (2.0 * step)
    return np.abs(derivative * error)


def finite_errorbar(axis, x, y, yerr, marker, **kwargs):
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(yerr)

    kwargs.setdefault("capsize", 3)
    kwargs.setdefault("capthick", 0.8)
    kwargs.setdefault("elinewidth", 0.8)

    axis.errorbar(
        x[valid],
        y[valid],
        yerr=yerr[valid],
        fmt=marker,
        **kwargs,
    )

def make_plot(data_path: Path, output_path: Path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.5, "lines.linewidth": 1.0, "lines.markersize": 4,
        "xtick.direction": "in", "ytick.direction": "in",
        "legend.frameon": False, "svg.fonttype": "none",
    })
    data = load_data(data_path)
    rb = data[("Rb", "87Rb")]
    best = data[("CaF", "|1^-,0>")]
    worst = data[("CaF", "|2,-2>")]

    rb_fit = fit_suppression(*rb, 1.0e-3, 0.5)
    best_fit = fit_suppression(
        *(array[best[0] >= 0.048] for array in best), 1.0e-4, 0.2
    )
    worst_fit = fit_suppression(
        *(array[worst[0] >= 0.086] for array in worst), 1.0e-4, 0.2
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(6.75, 2.8125), sharex="col", constrained_layout=True
    )
    ax_a, ax_b, ax_c, ax_d = axes.ravel()
    teal = "#328A8E"

    rb_x = np.linspace(rb[0].min(), rb[0].max(), 400)
    ax_a.errorbar(
    rb[0],
    rb[1],
    yerr=rb[2],
    fmt="o",
    color=teal,
    **errorbar_style,
)
    ax_a.plot(rb_x, rb_fit[0] * suppression(rb_x, rb_fit[1]), "--", color="black")
    ax_a.set(yscale="log", ylim=(0.1, 100), ylabel=r"Flux (s$^{-1}$)")
    ax_a.set_title(r"$^{87}$Rb")

    markers = iter(["^", "o", "s", "D", "P", "v", "h", ">", "<", "p", "*"])
    for key, values in data.items():
        if key[0] != "CaF" or key == ("CaF", "|2,-2>"):
            continue
        finite_errorbar(
            ax_b, *values, next(markers), color="0.70", alpha=0.35,
            ecolor="0.80", capsize=3,capthick=0.8,
        )
    finite_errorbar(
        ax_b, *worst, "X", color="#8E5732", alpha=0.95,
        ecolor="lightgray", capsize=3,capthick=0.8,
    )
    finite_errorbar(
        ax_b, *best, "8", color="#57328E", alpha=0.95,
        ecolor="lightgray", capsize=3,
    )
    best_x = np.linspace(0.0, best[0].max() + 0.05, 400)
    worst_x = np.linspace(0.0, worst[0].max() + 0.05, 400)
    ax_b.plot(best_x, best_fit[0] * suppression(best_x, best_fit[1]), "--", color="black")
    ax_b.plot(worst_x, worst_fit[0] * suppression(worst_x, worst_fit[1]), "--", color="black")
    ax_b.set(yscale="log", ylim=(0.05, 3010), xlim=(-0.009, 0.12), ylabel=r"Flux (s$^{-1}$)")
    ax_b.set_title("CaF")

    rb_fill = filling_fraction(rb[1], 4, 0.5, 75.0)
    rb_fill_error = filling_error(rb[1], rb[2], 4, 0.5, 75.0,)
    ax_c.errorbar(rb[0], rb_fill, yerr=rb_fill_error, fmt="o", color=teal,**errorbar_style)
    ax_c.plot(
        rb_x,
        filling_fraction(rb_fit[0] * suppression(rb_x, rb_fit[1]), 4, 0.5, 75.0),
        "--", color="black",
    )
    ax_c.axhline(0.94, linestyle=":", color="grey")
    ax_c.set(xlabel="Radial barrier height (mK)", ylabel=r"Fill fraction, $\eta$", ylim=(0.45, 1.0))

    for values, marker, colour, label in (
        (worst, "X", "#8E5732", r"$|2,\pm2\rangle$"),
        (best, "8", "#57328E", r"$|1^-,0\rangle$"),
    ):
        fill = filling_fraction(values[1], 4, 0.35, 15.0)
        error = filling_error(values[1], values[2], 4, 0.35, 15.0)
        finite_errorbar(
            ax_d, values[0], fill, error, marker, color=colour,
            ecolor="lightgray", capsize=3, label=label,
        )
    best_fill_fit = filling_fraction(best_fit[0] * suppression(best_x, best_fit[1]), 4, 0.35, 15.0)
    worst_fill_fit = filling_fraction(worst_fit[0] * suppression(worst_x, worst_fit[1]), 4, 0.35, 15.0)
    ax_d.plot(best_x, best_fill_fit, "--", color="black")
    ax_d.plot(worst_x, worst_fill_fit, "--", color="black")
    ax_d.axhline(np.nanmax(best_fill_fit), linestyle=":", color="grey")
    ax_d.set(xlabel="Radial barrier height (mK)", ylabel=r"Fill fraction, $\eta$", xlim=(-0.009, 0.14), ylim=(0.25, 1.0))
    ax_d.legend(loc="lower right")

    for label, axis in zip("abcd", (ax_a, ax_b, ax_c, ax_d)):
        axis.text(-0.18, 1.10, f"({label})", transform=axis.transAxes, va="top")
        axis.minorticks_off()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    make_plot(args.data, args.output)

