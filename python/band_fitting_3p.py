"""
fit_two_band_K.py

Compares the two-band k.p model around the K valley with DFT bands from the CSV
written by extract_band_K.py (columns: kx, ky, e_c, e_v; k in 1/A, E in eV).

Model:
    E_pm(k) = [Ev + Ec + (alpha + beta) k^2] / 2
              +/- sqrt( ([Eg + (beta - alpha) k^2] / 2)^2 + gamma^2 k^2 )
with
    Ec = min(e_c),  Ev = max(e_v),  Eg = Ec - Ev,  k^2 = kx^2 + ky^2

Effective masses:
    m_c* = hbar^2 / (2 (beta + gamma^2/Eg))
    m_h* = hbar^2 / (2 (gamma^2/Eg - alpha))

Units: alpha, beta in eV*A^2, gamma in eV*A, k in 1/A, E in eV.
Masses are reported in units of the free-electron mass m_e.

Edit the settings below and run:  python fit_two_band_K.py
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================== SETTINGS ====================================
CSV_FILE = "Ek_K_valley.csv"     # output of extract_band_K.py
ALPHA    = 0.593                 # eV*A^2
BETA     = 1.28                 # eV*A^2
GAMMA    = 3.58                  # eV*A
OUT_PNG  = "test.png"    # plot file
# ============================================================================

HBAR2_2ME = 3.80998212  # hbar^2 / 2*m_e in eV*A^2


def two_band_energies(k, Ec, Ev, alpha, beta, gamma):
    """Return E+(k) and E-(k) of the two-band model (k in 1/A, E in eV)."""
    Eg = Ec - Ev
    k2 = k**2
    mid = (Ev + Ec + (alpha + beta) * k2) / 2
    root = np.sqrt(((Eg + (beta - alpha) * k2) / 2) ** 2 + gamma**2 * k2)
    return mid + root, mid - root


def effective_masses(Eg, alpha, beta, gamma):
    """Electron and hole effective masses in units of m_e.

    m* = hbar^2 / (2 X)  ->  m*/m_e = (hbar^2 / 2 m_e) / X
    """
    m_c = HBAR2_2ME / (beta + gamma**2 / Eg)
    m_h = HBAR2_2ME / (gamma**2 / Eg - alpha)
    return m_c, m_h


def errors(model, dft):
    """RMSE, absolute L2-norm error and relative L2-norm error (model vs DFT)."""
    diff = model - dft
    rmse = np.sqrt(np.mean(diff**2))
    l2 = np.linalg.norm(diff)
    l2_rel = l2 / np.linalg.norm(dft)
    return rmse, l2, l2_rel


# ---- 1. read the DFT data ----
data = np.genfromtxt(CSV_FILE, delimiter=",", names=True)
kx, ky, e_c, e_v = data["kx"], data["ky"], data["e_c"], data["e_v"]
k = np.sqrt(kx**2 + ky**2)

Ec = e_c.min()
Ev = e_v.max()
Eg = Ec - Ev

# ---- 2. model energies at the DFT k-points ----
E_plus, E_minus = two_band_energies(k, Ec, Ev, ALPHA, BETA, GAMMA)

# ---- 3. effective masses ----
m_c, m_h = effective_masses(Eg, ALPHA, BETA, GAMMA)

# ---- 4. errors ----
rmse_c, l2_c, l2r_c = errors(E_plus, e_c)
rmse_v, l2_v, l2r_v = errors(E_minus, e_v)
rmse_t, l2_t, l2r_t = errors(np.concatenate([E_plus, E_minus]),
                             np.concatenate([e_c, e_v]))

print(f"Read {k.size} k-points from {CSV_FILE}")
print(f"Ec = {Ec:.5f} eV,  Ev = {Ev:.5f} eV,  Eg = {Eg:.5f} eV")
print(f"alpha = {ALPHA} eV*A^2,  beta = {BETA} eV*A^2,  gamma = {GAMMA} eV*A")
print()
print(f"Electron effective mass m_c* = {m_c:.4f} m_e")
print(f"Hole effective mass     m_h* = {m_h:.4f} m_e")
if m_c <= 0 or m_h <= 0:
    print("  Warning: a negative mass means the band curves the wrong way for these parameters.")
print()
print(f"{'':22s}{'RMSE (eV)':>12s}{'L2 (eV)':>12s}{'rel. L2':>12s}")
print(f"{'E+ vs e_c':22s}{rmse_c:12.6f}{l2_c:12.6f}{l2r_c:12.3e}")
print(f"{'E- vs e_v':22s}{rmse_v:12.6f}{l2_v:12.6f}{l2r_v:12.3e}")
print(f"{'Total (both bands)':22s}{rmse_t:12.6f}{l2_t:12.6f}{l2r_t:12.3e}")

# ---- 5. 3D plot: conduction and valence band, DFT points + model surfaces ----
# The model is a formula, so it is evaluated on a fine kx-ky mesh over the same
# area and drawn as a surface. DFT energies are shown as points at the grid k-points.
kx_fine = np.linspace(kx.min(), kx.max(), 80)
ky_fine = np.linspace(ky.min(), ky.max(), 80)
KX, KY = np.meshgrid(kx_fine, ky_fine)
Ep_mesh, Em_mesh = two_band_energies(np.sqrt(KX**2 + KY**2), Ec, Ev, ALPHA, BETA, GAMMA)

fig = plt.figure(figsize=(9, 8))
ax = fig.add_subplot(projection="3d")

# model surfaces
ax.plot_surface(KX, KY, Ep_mesh, cmap="Blues_r", alpha=0.55, linewidth=0, antialiased=True)
ax.plot_surface(KX, KY, Em_mesh, cmap="Reds", alpha=0.55, linewidth=0, antialiased=True)

# DFT data points
ax.scatter(kx, ky, e_c, color="navy", s=12, depthshade=False, label="DFT $e_c$")
ax.scatter(kx, ky, e_v, color="darkred", s=12, depthshade=False, label="DFT $e_v$")

# proxy entries so the surfaces appear in the legend
ax.plot([], [], color="tab:blue", lw=6, alpha=0.55, label=f"model $E_+$ (RMSE {rmse_c*1e3:.1f} meV)")
ax.plot([], [], color="tab:red", lw=6, alpha=0.55, label=f"model $E_-$ (RMSE {rmse_v*1e3:.1f} meV)")

ax.set_xlabel(r"$k_x$ ($\AA^{-1}$)", labelpad=8)
ax.set_ylabel(r"$k_y$ ($\AA^{-1}$)", labelpad=8)
ax.set_zlabel("E (eV)", labelpad=8)
ax.view_init(elev=15, azim=-60)
ax.legend(loc="upper left", fontsize=9)
ax.set_title(rf"$\alpha$ = {ALPHA}, $\beta$ = {BETA} eV$\AA^2$,  $\gamma$ = {GAMMA} eV$\AA$, $E_g$ = {Eg:.2f} eV" "\n"
             rf"$m_c^*$ = {m_c:.3f} $m_e$,  $m_h^*$ = {m_h:.3f} $m_e$,  "
             f"total RMSE = {rmse_t*1e3:.2f} meV", fontsize=11)

fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight")
print(f"\nWrote {OUT_PNG}")
plt.show()
