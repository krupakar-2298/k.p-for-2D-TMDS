#!/usr/bin/env python3
"""
Generate an N x N k-point grid (QE K_POINTS tpiba) around the K valley
of a hexagonal 2D lattice.

Edit the USER INPUTS block below, then run:  python gen_kgrid.py
"""
import numpy as np

# ======================= USER INPUTS (edit here) =======================
N = 11                      # points per axis (N x N grid)

# Spread relative to K, in 1/Angstrom
X_MIN, X_MAX = -0.05, 0.05
Y_MIN, Y_MAX = -0.05, 0.05

# Cell info from your QE input
CELLDM1_BOHR = 6.02822630 # celldm(1) in bohr
A1_ALAT = 0.992303713       # length of first lattice vector, CELL_PARAMETERS {alat}

OUTPUT_FILE = "kpoints.txt" # set to None to only print
# ========================================================================

BOHR_TO_ANG = 0.529177210903


def k_point_K(a1_alat):
    """
    K point in tpiba units (2*pi/alat) for the cell
        a1 = (a1, 0),  a2 = (-a1/2, a1*sqrt(3)/2)   [alat units]
    K = (b1 + b2)/3
    """
    s3 = np.sqrt(3.0)
    b1 = np.array([1.0 / a1_alat, 1.0 / (s3 * a1_alat)])
    b2 = np.array([0.0, 2.0 / (s3 * a1_alat)])
    return (b1 + b2) / 3.0


def make_grid(n, xmin, xmax, ymin, ymax, alat_ang, a1_alat, kz=0.0):
    """(n*n, 3) array of k-points in tpiba, kx outer / ky inner."""
    tpiba = 2.0 * np.pi / alat_ang            # 1/Angstrom per tpiba unit
    K = k_point_K(a1_alat)
    dx = np.linspace(xmin, xmax, n) / tpiba
    dy = np.linspace(ymin, ymax, n) / tpiba
    kpts = [(K[0] + x, K[1] + y, kz) for x in dx for y in dy]
    return np.array(kpts), K, tpiba


def main():
    alat_ang = CELLDM1_BOHR * BOHR_TO_ANG
    kpts, K, tpiba = make_grid(N, X_MIN, X_MAX, Y_MIN, Y_MAX, alat_ang, A1_ALAT)

    w = 1.0 / len(kpts)
    lines = ["K_POINTS tpiba", f"  {len(kpts)}"]
    lines += [f"  {kx:.10f} {ky:.10f} {kz:.10f} {w:.10f}" for kx, ky, kz in kpts]
    block = "\n".join(lines) + "\n"

    print(f"# alat = {alat_ang:.6f} A, 1 tpiba = {tpiba:.6f} 1/A")
    print(f"# K = ({K[0]:.10f}, {K[1]:.10f}) tpiba")
    print(f"# step_x = {(X_MAX - X_MIN) / (N - 1):.6f} 1/A, "
          f"step_y = {(Y_MAX - Y_MIN) / (N - 1):.6f} 1/A")
    print(block)

    if OUTPUT_FILE:
        with open(OUTPUT_FILE, "w") as f:
            f.write(block)
        print(f"# written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
