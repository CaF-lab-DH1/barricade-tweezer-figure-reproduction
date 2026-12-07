#!/usr/bin/env python3
"""Reproduce the paper's potential landscape and angular-barrier figure.

The input contains central slices through the saved CaF |F,m_F> = |2,+2>
barricade potential at the paper operating point. No machine-specific paths
are required; running this file writes PNG, PDF, and SVG versions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from scipy.interpolate import CubicSpline


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "potential_slices_paper_07_11.npz"
DEFAULT_OUTPUT = ROOT / "outputs" / "potental_plot2_F2_mFplus2"


def pi_formatter(value: float, _position: int) -> str:
    """Format angular ticks as multiples of pi."""
    fraction = value / np.pi
    if np.isclose(fraction, -1.0):
        return r"$-\pi$"
    if np.isclose(fraction, -0.5):
        return r"$-\pi/2$"
    if np.isclose(fraction, 0.0):
        return "0"
    if np.isclose(fraction, 0.5):
        return r"$\pi/2$"
    if np.isclose(fraction, 1.0):
        return r"$\pi$"
    return rf"${fraction:.1f}\pi$"


def angular_barrier(
    coordinate_um: np.ndarray,
    potential_xz_mK: np.ndarray,
    number_of_bins: int = 181,
) -> tuple[np.ndarray, np.ndarray]:
    """Return max_r U(r, theta) from the axial potential slice.

    This follows the convention used in the original paper script: theta is
    obtained with arctan2(z, x), so theta=0 is the positive radial direction
    and theta=pi/2 is the positive axial direction.
    """
    radial_um, axial_um = np.meshgrid(
        coordinate_um, coordinate_um, indexing="ij"
    )
    theta = np.arctan2(axial_um, radial_um).ravel()
    potential = potential_xz_mK.ravel()

    edges = np.linspace(-np.pi, np.pi, number_of_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    indices = np.digitize(theta, edges) - 1

    maxima = np.full(number_of_bins, np.nan)
    for index in range(number_of_bins):
        selected = indices == index
        if np.any(selected):
            maxima[index] = np.nanmax(potential[selected])

    valid = np.isfinite(maxima)
    centres = centres[valid]
    maxima = maxima[valid]


    theta_periodic = np.concatenate(
        ([centres[-1] - 2.0 * np.pi], centres, [centres[0] + 2.0 * np.pi])
    )
    maxima_periodic = np.concatenate(([maxima[-1]], maxima, [maxima[0]]))
    spline = CubicSpline(theta_periodic, maxima_periodic, bc_type="periodic")
    theta_fine = np.linspace(-np.pi, np.pi, 721)
    return theta_fine, np.maximum(0.0, spline(theta_fine))


def make_figure(data_path: Path, output_stem: Path) -> None:
    """Create the upload-ready paper figure."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.0,
            "svg.fonttype": "none",
            "savefig.transparent": False,
        }
    )

    with np.load(data_path) as data:
        coordinate_um = np.asarray(data["coordinate_um"], dtype=float)
        potential_xz_mK = np.asarray(data["potential_xz_mK"], dtype=float)
        state = str(data["state"]) if "state" in data.files else ""
        power_attractive_mW = (
            float(data["power_attractive_mW"])
            if "power_attractive_mW" in data.files
            else np.nan
        )
        power_repulsive_mW = (
            float(data["power_repulsive_mW"])
            if "power_repulsive_mW" in data.files
            else np.nan
        )

    # Downsample only the 3D rendering. The angular barrier is evaluated from
    # the complete 501 x 501 numerical slice.
    step = 2
    coordinate_plot = coordinate_um[::step]
    potential_plot = potential_xz_mK[::step, ::step]
    radial_um, axial_um = np.meshgrid(
        coordinate_plot, coordinate_plot, indexing="ij"
    )

    colour_norm = TwoSlopeNorm(
        vmin=min(-1.2, float(np.nanmin(potential_xz_mK))),
        vcenter=0.0,
        vmax=max(0.25, float(np.nanmax(potential_xz_mK))),
    )
    colourmap = plt.get_cmap("plasma")
    face_colours = colourmap(colour_norm(potential_plot))

    figure = plt.figure(figsize=(3.375, 5.5))
    layout = gridspec.GridSpec(2, 1, height_ratios=[2.0, 0.32], hspace=0.24)

    axis_3d = figure.add_subplot(
        layout[0], projection="3d", computed_zorder=False
    )
    surface = axis_3d.plot_surface(
        axial_um,
        radial_um,
        potential_plot,
        facecolors=face_colours,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
        alpha=0.88,
        rasterized=True,
        zorder=2,
    )
    surface.set_rasterized(True)

    potential_min = float(np.nanmin(potential_plot))
    potential_max = float(np.nanmax(potential_plot))
    potential_range = potential_max - potential_min
    floor = potential_min - 0.10 * potential_range
    floor_surface = axis_3d.plot_surface(
        axial_um,
        radial_um,
        np.full_like(potential_plot, floor),
        facecolors=face_colours,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
        rasterized=True,
        zorder=0,
    )
    floor_surface.set_rasterized(True)

    centre = int(np.argmin(np.abs(coordinate_plot)))
    boundary = 5.45
    axis_3d.plot(
        axial_um[centre, :],
        np.full(coordinate_plot.size, boundary),
        potential_plot[centre, :],
        color="black",
        lw=1.1,
        zorder=8,
    )
    axis_3d.plot(
        np.full(coordinate_plot.size, boundary),
        radial_um[:, centre],
        potential_plot[:, centre],
        color="black",
        lw=1.1,
        zorder=8,
    )

    # Illustrate the polar angle used in panel (b) on the floor projection.
    example_angle = np.pi / 4
    marker_rotation = -np.pi / 2  
    ray_length = 3.7
    angle_floor = floor + 0.025 * potential_range

    angle_1 = marker_rotation
    angle_2 = marker_rotation + example_angle

    # First ray
    axis_3d.plot(
        [0, ray_length * np.cos(angle_1)],
        [0, ray_length * np.sin(angle_1)],
        [angle_floor, angle_floor],
        color="black",
        lw=0.9,
        zorder=12,
    )

    # Second ray
    axis_3d.plot(
        [0, ray_length * np.cos(angle_2)],
        [0, ray_length * np.sin(angle_2)],
        [angle_floor, angle_floor],
        color="black",
        lw=0.9,
        zorder=12,
    )

    # Angle arc
    arc_radius = 2.7
    arc_angles = np.linspace(angle_1, angle_2, 80)

    axis_3d.plot(
        arc_radius * np.cos(arc_angles),
        arc_radius * np.sin(arc_angles),
        np.full_like(arc_angles, angle_floor),
        color="black",
        ls="--",
        lw=0.9,
        zorder=12,
    )

    # Theta label
    label_angle = 0.5 * (angle_1 + angle_2)

    axis_3d.text(
        1.2 * arc_radius * np.cos(label_angle),
        1.2 * arc_radius * np.sin(label_angle),
        angle_floor,
        r"$\theta$",
        fontsize=10,
        ha="center",
        va="center",
        zorder=12,
    )

    axis_3d.set(
        xlim=(-boundary, boundary),
        ylim=(-boundary, boundary),
        xlabel=r"Axial position ($\mu$m)",
        ylabel=r"Radial position ($\mu$m)",
        zlabel="Potential (mK)",
    )
    axis_3d.view_init(elev=20, azim=-145, roll=0.5)
    axis_3d.zaxis._axinfo["juggled"] = (1, 2, 0)
    for axis in (axis_3d.xaxis, axis_3d.yaxis, axis_3d.zaxis):
        axis.set_major_locator(MaxNLocator(4))
        axis._axinfo["grid"]["linewidth"] = 0.3
    axis_3d.text2D(
        0.02, 0.98, "(a)", transform=axis_3d.transAxes, ha="left", va="top"
    )

    angle, barrier = angular_barrier(coordinate_um, potential_xz_mK)
    axis_barrier = figure.add_subplot(layout[1])
    axis_barrier.plot(angle, barrier, color="#b2084f", lw=1.5)
    axis_barrier.set(
        xlim=(-np.pi, np.pi),
        ylim=(-0.01, max(0.27, 1.08 * float(np.nanmax(barrier)))),
        xlabel=r"Polar angle, $\theta$ (rad)",
        ylabel="Barrier height (mK)",
    )
    axis_barrier.set_xticks([-np.pi, -np.pi / 2.0, 0.0, np.pi / 2.0, np.pi])
    axis_barrier.xaxis.set_major_formatter(FuncFormatter(pi_formatter))
    axis_barrier.tick_params(which="both", direction="in", top=True, right=True)
    axis_barrier.text(
        -0.045,
        1.22,
        "(b)",
        transform=axis_barrier.transAxes,
        ha="left",
        va="top",
    )

    # Preserve state and power metadata without covering the paper panel.
    metadata = []
    if state:
        metadata.append(f"CaF {state}")
    if np.isfinite(power_attractive_mW):
        metadata.append(f"P_att={power_attractive_mW:.9f} mW")
    if np.isfinite(power_repulsive_mW):
        metadata.append(f"P_rep={power_repulsive_mW:.9f} mW")
    if metadata:
        figure.set_label(", ".join(metadata))

    figure.subplots_adjust(
        left=0.16, right=0.98, top=0.985, bottom=0.105, hspace=0.12
    )
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    save_options = {"dpi": 600, "bbox_inches": "tight", "pad_inches": 0.02}
    figure.savefig(output_stem.with_suffix(".png"), **save_options)
    figure.savefig(output_stem.with_suffix(".pdf"), **save_options)
    figure.savefig(output_stem.with_suffix(".svg"), **save_options)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    make_figure(arguments.data, arguments.output_stem)
