"""
extract_band_K.py  (corrected)

Reads E(kx, ky) from a Quantum ESPRESSO bands output (bands.out), shifts the
k-grid so the K valley sits at the origin, converts kx, ky from 2*pi/alat
(tpiba) to 1/Angstrom, and saves the conduction and valence band to a CSV file
with columns: kx, ky, e_c, e_v

Changes from the previous version:
  1. alat is taken from celldm(1) (the unit QE uses for tpiba), not from the
     physical lattice constant.
  2. K is computed from the cell vectors in CELL_PARAMETERS {alat}, the same way
     gen_kgrid.py does it, instead of being typed in by hand.
  3. The scissor shift on the conduction band is a named setting.
  4. Sanity checks: number of energies per band, distance of the nearest grid
     point to K, and where the band edges sit relative to K.

Edit the settings below and run:  python extract_band_K.py
"""

import re
import numpy as np

# ============================== SETTINGS ====================================
BANDS_FILE   = "bands.out"                 # QE output with xk=( ... ) and e( n - n) lines
CELLDM1_BOHR = 6.02822630                  # celldm(1) from the pw.x input, in bohr
A1_ALAT      = (0.992303713, 0.000000000)  # CELL_PARAMETERS {alat}, first vector (x, y)
A2_ALAT      = (-0.496151856, 0.859360223) # CELL_PARAMETERS {alat}, second vector (x, y)
VB_INDEX     = 13                          # valence band index (1-based, as in QE)
CB_INDEX     = 14                          # conduction band index (1-based, as in QE)
SCISSOR      = 0.11401                   # eV added to the conduction band (0.0 for none)
OUT_CSV      = "Ek_K_valley.csv"   # output file
# ============================================================================

BOHR_TO_ANG = 0.529177210903


def k_point_K(a1, a2):
    """K = (b1 + b2)/3 in units of 2*pi/alat, from the in-plane cell vectors (alat units).

    Uses the same convention as gen_kgrid.py, so the two scripts agree.
    """
    A = np.array([a1, a2], dtype=float)
    B = np.linalg.inv(A).T          # rows are b1, b2 in units of 2*pi/alat
    return (B[0] + B[1]) / 3.0


# ---- 1. read k-points and the VB / CB energies ----
kpts, e_c, e_v = [], [], []
with open(BANDS_FILE) as f:
    for line in f:
        # k-point line:  xk=(   0.23333,   0.47800,   0.00000  )
        mk = re.search(r"xk=\(\s*([-\d.Ee+]+),\s*([-\d.Ee+]+),", line)
        if mk:
            kpts.append([float(mk.group(1)), float(mk.group(2))])
            continue
        # energy line:   e( 13 - 13) =     -5.96481  eV
        me = re.search(r"e\(\s*(\d+)\s*-\s*\d+\)\s*=\s*([-\d.Ee+]+)\s*eV", line)
        if me:
            band, e = int(me.group(1)), float(me.group(2))
            if band == CB_INDEX:
                e_c.append(e)
            elif band == VB_INDEX:
                e_v.append(e)

k = np.array(kpts)                   # shape (nk, 2), units of 2*pi/alat
e_c = np.array(e_c) + SCISSOR        # conduction band, eV (scissor-shifted)
e_v = np.array(e_v)                  # valence band, eV
print(f"Read {len(k)} k-points from {BANDS_FILE}: "
      f"{len(e_c)} values for band {CB_INDEX}, {len(e_v)} for band {VB_INDEX}")
if not (len(k) == len(e_c) == len(e_v)) or len(k) == 0:
    raise ValueError("Number of k-points and band energies do not match. "
                     "Check BANDS_FILE, VB_INDEX and CB_INDEX.")

# ---- 2. lattice unit and K valley position ----
alat_ang = CELLDM1_BOHR * BOHR_TO_ANG     # alat used by QE for tpiba, in Angstrom
tpiba = 2 * np.pi / alat_ang              # 1 unit of 2*pi/alat in 1/Angstrom
K = k_point_K(A1_ALAT, A2_ALAT)

print(f"alat = {alat_ang:.6f} A,  1 tpiba = {tpiba:.6f} 1/A")
print(f"K = ({K[0]:.10f}, {K[1]:.10f}) 2pi/alat = "
      f"({K[0]*tpiba:.6f}, {K[1]*tpiba:.6f}) 1/A")

# ---- 3. shift so that K is at the origin and convert to 1/Angstrom ----
k_shifted = (k - K) * tpiba

# ---- 4. sanity checks ----
r = np.hypot(k_shifted[:, 0], k_shifted[:, 1])
i_near = r.argmin()
print(f"Nearest grid point to K: {r[i_near]:.2e} 1/A away "
      f"(0 means K is on the grid)")
if r[i_near] > 1e-4:
    print("  Warning: K is not on the grid. Use an odd N in gen_kgrid.py, and check "
          "that CELLDM1_BOHR and the cell vectors match the pw.x input.")

i_c, i_v = e_c.argmin(), e_v.argmax()
print(f"CB minimum at ({k_shifted[i_c, 0]:+.5f}, {k_shifted[i_c, 1]:+.5f}) 1/A, "
      f"VB maximum at ({k_shifted[i_v, 0]:+.5f}, {k_shifted[i_v, 1]:+.5f}) 1/A")
if max(r[i_c], r[i_v]) > 1e-4:
    print("  Warning: a band edge is not at K. Check K, alat, and the band indices.")

print(f"k range: kx {k_shifted[:, 0].min():+.5f} to {k_shifted[:, 0].max():+.5f}, "
      f"ky {k_shifted[:, 1].min():+.5f} to {k_shifted[:, 1].max():+.5f} 1/A, "
      f"|k| max {r.max():.5f} 1/A")

# ---- 5. save CSV ----
np.savetxt(OUT_CSV, np.column_stack([k_shifted, e_c, e_v]),
           delimiter=",", fmt="%.8f", header="kx,ky,e_c,e_v", comments="")

print(f"Wrote {OUT_CSV}  (kx, ky in 1/A; e_c = band {CB_INDEX} + {SCISSOR} eV, "
      f"e_v = band {VB_INDEX}, in eV)")
print(f"Gap on the grid: {e_c.min() - e_v.max():.5f} eV")
