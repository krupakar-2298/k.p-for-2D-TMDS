#!/usr/bin/env python3
"""
evaluate_two_band_K.py

Evaluate the explicitly derived K-valley two-band k.p Hamiltonian to DFT bands.

Expected CSV columns (from extract_band_K.py):
    kx, ky, e_c, e_v
with k in 1/Angstrom and energies in eV.

K-valley Hamiltonian (tau = +1), in the basis (VB, CB):
    H_K = [[Ev + alpha*k^2,       gamma*q_- + kappa*q_+^2
                                      - (eta/2)*k^2*q_-],
           [conjugate(H12),       Ec + beta*k^2]]

where q_+ = kx + i*ky, q_- = kx - i*ky, k^2 = kx^2 + ky^2.
The model bands are the two eigenvalues of this Hermitian matrix.

The five Hamiltonian parameters are supplied directly by the user below;
no optimizer or parameter sweep is performed.
The band gap is fixed by FIXED_EG (default 1.86 eV); the band-gap centre
is aligned to the DFT band-edge centre. Set FIXED_EG = None to use the
gap estimated from the input DFT data instead.

Units:
    alpha, beta, kappa : eV Angstrom^2
    gamma              : eV Angstrom
    eta                : eV Angstrom^3
    k                  : Angstrom^-1
"""

import numpy as np
import matplotlib.pyplot as plt

# hbar^2/(2*m_e), in eV Angstrom^2.
HBAR2_OVER_2ME = 3.80998212

# ============================== SETTINGS ====================================
CSV_FILE = "Ek_K_valley.csv"

# Keep the gap used in your previous fitting discussion.
# Set to None to take Eg = min(e_c) - max(e_v) from the CSV.
FIXED_EG = None  # eV


# Enter the k.p parameters to be evaluated (no fitting/optimization).
# Best fit to the 11x11 grid, +/-0.05 1/A, Eg = 1.86 eV
#   (m_c* = 0.469, m_h* = 0.572, RMSE ~0.14 meV).
# Best fit to the 21x21 grid, +/-0.10 1/A: 0.689, 0.689, -3.707, -1.232, -13.95
ALPHA = 0.689       # eV Angstrom^2
BETA  = 0.689       # eV Angstrom^2
GAMMA = -3.707      # eV Angstrom
KAPPA = -1.232      # eV Angstrom^2
ETA   = -13.95      # eV Angstrom^3

OUT_PNG = "best_fit_5p.png"
N_TICKS = 5         # number of tick labels on the kx and ky axes of the plot
# ============================================================================


def k_valley_hamiltonian(kx, ky, Ev, Ec, alpha, beta, gamma, kappa, eta):
    """Return H_K(kx,ky), with final matrix axes (2,2)."""
    k2 = kx**2 + ky**2
    q_plus = kx + 1j * ky
    q_minus = kx - 1j * ky

    h11 = Ev + alpha * k2
    h22 = Ec + beta * k2
    h12 = gamma * q_minus + kappa * q_plus**2 - 0.5 * eta * k2 * q_minus

    H = np.empty(np.shape(k2) + (2, 2), dtype=complex)
    H[..., 0, 0] = h11
    H[..., 1, 1] = h22
    H[..., 0, 1] = h12
    H[..., 1, 0] = np.conjugate(h12)
    return H


def k_valley_energies(kx, ky, Ev, Ec, alpha, beta, gamma, kappa, eta):
    """Return lower (VB) and upper (CB) eigenvalues of H_K."""
    H = k_valley_hamiltonian(kx, ky, Ev, Ec, alpha, beta, gamma, kappa, eta)
    eigvals = np.linalg.eigvalsh(H)
    return eigvals[..., 1], eigvals[..., 0]  # conduction, valence


def band_edge_effective_masses(Eg, alpha, beta, gamma):
    """Calculate band-edge electron and hole masses in units of m_e.

    Near k=0:
        E_c(k) = +Eg/2 + A_c*k^2 + O(k^3)
        E_v(k) = -Eg/2 + A_v*k^2 + O(k^3)
    with A_c = beta + gamma^2/Eg and A_v = alpha - gamma^2/Eg.
    """
    if Eg <= 0:
        raise ValueError("Eg must be positive to calculate effective masses.")

    A_c = beta + gamma**2 / Eg
    A_v = alpha - gamma**2 / Eg

    m_c = HBAR2_OVER_2ME / A_c if A_c > 0 else np.nan
    m_h = HBAR2_OVER_2ME / (-A_v) if A_v < 0 else np.nan
    m_v_electron = HBAR2_OVER_2ME / A_v if A_v != 0 else np.nan

    return m_c, m_h, m_v_electron, A_c, A_v


def l2_metrics(model, reference):
    diff = model - reference
    rmse = np.sqrt(np.mean(diff**2))
    l2 = np.linalg.norm(diff)
    denom = np.linalg.norm(reference)
    rel_l2 = l2 / denom if denom != 0 else np.nan
    return rmse, l2, rel_l2


def max_error(model, reference, kx, ky):
    """Largest absolute error (model - DFT), its sign, and the k-point where it occurs."""
    diff = model - reference
    i = np.argmax(np.abs(diff))
    return np.abs(diff[i]), diff[i], kx[i], ky[i]


# ---- 1. Read DFT data ----
data = np.genfromtxt(CSV_FILE, delimiter=",", names=True)
required = {"kx", "ky", "e_c", "e_v"}
if data.dtype.names is None or not required.issubset(data.dtype.names):
    raise ValueError(
        f"{CSV_FILE} must contain columns {sorted(required)}; "
        f"found {data.dtype.names}"
    )

kx = np.atleast_1d(data["kx"]).astype(float)
ky = np.atleast_1d(data["ky"]).astype(float)
dft_cb = np.atleast_1d(data["e_c"]).astype(float) 
dft_vb = np.atleast_1d(data["e_v"]).astype(float)

valid = np.isfinite(kx) & np.isfinite(ky) & np.isfinite(dft_cb) & np.isfinite(dft_vb)
kx, ky, dft_cb, dft_vb = kx[valid], ky[valid], dft_cb[valid], dft_vb[valid]
if kx.size == 0:
    raise ValueError("No valid k-points were found in the CSV file.")

# Band-edge reference and gap.
Ec_dft = np.min(dft_cb)
Ev_dft = np.max(dft_vb)
Eg_dft = Ec_dft - Ev_dft
if Eg_dft <= 0:
    raise ValueError(f"DFT band gap is not positive: {Eg_dft:.6f} eV")

Eg = Eg_dft if FIXED_EG is None else float(FIXED_EG)
if Eg <= 0:
    raise ValueError("FIXED_EG must be positive or None.")

# Preserve the DFT band-gap centre while imposing the selected gap.
E_mid = 0.5 * (Ec_dft + Ev_dft)
Ev = E_mid - 0.5 * Eg
Ec = E_mid + 0.5 * Eg

# ---- 2. Use the user-supplied K-valley Hamiltonian parameters ----
alpha = float(ALPHA)
beta = float(BETA)
gamma = float(GAMMA)
kappa = float(KAPPA)
eta = float(ETA)

parameters = np.array([alpha, beta, gamma, kappa, eta], dtype=float)
if not np.all(np.isfinite(parameters)):
    raise ValueError("ALPHA, BETA, GAMMA, KAPPA and ETA must all be finite numbers.")

# ---- 2a. Calculate band-edge effective masses ----
m_c, m_h, m_v_electron, cb_curvature, vb_curvature = band_edge_effective_masses(
    Eg, alpha, beta, gamma
)

# ---- 3. Evaluate model bands and errors ----
model_cb, model_vb = k_valley_energies(
    kx, ky, Ev, Ec, alpha, beta, gamma, kappa, eta
)
rmse_c, l2_c, l2r_c = l2_metrics(model_cb, dft_cb)
rmse_v, l2_v, l2r_v = l2_metrics(model_vb, dft_vb)
rmse_all, l2_all, l2r_all = l2_metrics(
    np.concatenate((model_cb, model_vb)),
    np.concatenate((dft_cb, dft_vb)),
)
max_c, signed_c, kxc, kyc = max_error(model_cb, dft_cb, kx, ky)
max_v, signed_v, kxv, kyv = max_error(model_vb, dft_vb, kx, ky)
max_all = max(max_c, max_v)

print("\n================ K-VALLEY MODEL EVALUATION ================")
print(f"Read {kx.size} valid k-points from {CSV_FILE}")
print(f"DFT gap from extrema        = {Eg_dft:.6f} eV")
print(f"Gap used in model            = {Eg:.6f} eV")
print(f"DFT band-gap centre          = {E_mid:.6f} eV")
print(f"Model Ev at k=0              = {Ev:.6f} eV")
print(f"Model Ec at k=0              = {Ec:.6f} eV")
print("\nUser-supplied Hamiltonian parameters:")
print(f"alpha = {alpha: .8f} eV Angstrom^2")
print(f"beta  = {beta: .8f} eV Angstrom^2")
print(f"gamma = {gamma: .8f} eV Angstrom")
print(f"kappa = {kappa: .8f} eV Angstrom^2")
print(f"eta   = {eta: .8f} eV Angstrom^3")

print("\nBand-edge effective masses (at k = 0):")
print(f"CB quadratic coefficient A_c = {cb_curvature:.8f} eV Angstrom^2")
print(f"VB quadratic coefficient A_v = {vb_curvature:.8f} eV Angstrom^2")
if np.isfinite(m_c):
    print(f"Conduction-band electron mass = {m_c:.6f} m_e")
else:
    print("Conduction-band electron mass = undefined (CB curvature is not positive)")
if np.isfinite(m_h):
    print(f"Valence-band hole mass        = {m_h:.6f} m_e")
else:
    print("Valence-band hole mass        = undefined (VB curvature is not negative)")
if np.isfinite(m_v_electron):
    print(f"Valence-band electron mass    = {m_v_electron:.6f} m_e (signed)")
print("Note: kappa and eta affect higher-order dispersion, not these band-edge masses.")

print("\nModel-versus-DFT errors (no optimization performed):")
print(f"{'Band':18s}{'RMSE (eV)':>14s}{'Max |err| (eV)':>16s}{'L2 (eV)':>14s}{'rel. L2':>14s}")
print(f"{'Conduction':18s}{rmse_c:14.6e}{max_c:16.6e}{l2_c:14.6e}{l2r_c:14.6e}")
print(f"{'Valence':18s}{rmse_v:14.6e}{max_v:16.6e}{l2_v:14.6e}{l2r_v:14.6e}")
print(f"{'Both bands':18s}{rmse_all:14.6e}{max_all:16.6e}{l2_all:14.6e}{l2r_all:14.6e}")

print("\nLargest errors (model - DFT):")
print(f"Conduction: {signed_c*1e3:+.3f} meV at (kx, ky) = ({kxc:+.5f}, {kyc:+.5f}) 1/A, "
      f"|k| = {np.hypot(kxc, kyc):.5f} 1/A")
print(f"Valence:    {signed_v*1e3:+.3f} meV at (kx, ky) = ({kxv:+.5f}, {kyv:+.5f}) 1/A, "
      f"|k| = {np.hypot(kxv, kyv):.5f} 1/A")

# ---- 4. Plot DFT points and K-valley model surfaces ----
kx_fine = np.linspace(kx.min(), kx.max(), 100)
ky_fine = np.linspace(ky.min(), ky.max(), 100)
KX, KY = np.meshgrid(kx_fine, ky_fine)
CB_mesh, VB_mesh = k_valley_energies(
    KX, KY, Ev, Ec, alpha, beta, gamma, kappa, eta
)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(projection="3d")

ax.plot_surface(KX, KY, CB_mesh, cmap="Blues_r", alpha=0.55,
                linewidth=0, antialiased=True)
ax.plot_surface(KX, KY, VB_mesh, cmap="Reds", alpha=0.55,
                linewidth=0, antialiased=True)

ax.scatter(kx, ky, dft_cb, color="navy", s=12, depthshade=False,
           label="DFT conduction")
ax.scatter(kx, ky, dft_vb, color="darkred", s=12, depthshade=False,
           label="DFT valence")

ax.plot([], [], color="tab:blue", lw=6, alpha=0.55,
        label=f"model CB (RMSE {rmse_c*1e3:.2f}, max {max_c*1e3:.2f} meV)")
ax.plot([], [], color="tab:red", lw=6, alpha=0.55,
        label=f"model VB (RMSE {rmse_v*1e3:.2f}, max {max_v*1e3:.2f} meV)")

ax.set_xlabel(r"$k_x$ ($\AA^{-1}$)", labelpad=8)
ax.set_ylabel(r"$k_y$ ($\AA^{-1}$)", labelpad=8)
ax.set_zlabel("Energy (eV)", labelpad=8)

# Exactly N_TICKS evenly spaced labels on kx and ky, from the grid minimum to maximum.
ax.set_xticks(np.linspace(kx.min(), kx.max(), N_TICKS))
ax.set_yticks(np.linspace(ky.min(), ky.max(), N_TICKS))
# "+ 0.0" turns a tiny negative centre value into 0.000 instead of -0.000
tick_fmt = plt.FuncFormatter(lambda v, pos: f"{round(v, 3) + 0.0:.3f}")
ax.xaxis.set_major_formatter(tick_fmt)
ax.yaxis.set_major_formatter(tick_fmt)
ax.view_init(elev=18, azim=-60)
ax.legend(loc="upper left", fontsize=9)
ax.set_title(
    rf"K-valley model: $E_g={Eg:.3f}$ eV" "\n"
    rf"$\alpha={alpha:.3f}$, $\beta={beta:.3f}$, "
    rf"$\gamma={gamma:.3f}$, $\kappa={kappa:.3f}$, "
    rf"$\eta={eta:.3f}$" "\n"
    rf"$m_c^*$ = {m_c:.3f} $m_e$,  $m_h^*$ = {m_h:.3f} $m_e$""\n" 
    rf"Combined RMSE = {rmse_all*1e3:.2f} meV, max |error| = {max_all*1e3:.2f} meV",
    fontsize=10,
)

fig.savefig(OUT_PNG, dpi=250, bbox_inches="tight")
print(f"\nWrote plot: {OUT_PNG}")
plt.show()
