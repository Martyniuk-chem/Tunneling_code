import os
import sys
import importlib.util
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import cupy as cp
    GPU = True
except ImportError:
    cp = np                       # CPU if there is no cupy
    GPU = False

AMU_TO_ME = 1822.888486           # amu -> m_e
HARTREE_TO_CM = 219474.6314       # Hartree -> cm-1
kB = 3.166811563e-6               # Hartree/K
R_KCAL = 1.987204e-3              # kcal/(mol K)
K_RATIO_298 = 0.915               # K_H/K_D (PCM water), only at 298 K
ISOTOPOLOGUES = ["PhCH2OH", "PhCD2OH", "PhCHDOH_Htr", "PhCDHOH_Dtr"]


# =========================
# 1. Input data and parameters
# =========================
def READ_DATA(DATA):
    '''
    Method for reading IRC data
    Input:
        - DATA - opened data.npz
    Output:
        - H - cartesian hessians
        - coords, energies, grads - geometries, energies and gradients along IRC, au
        - masses - atomic masses, m_e
        - ts_idx - idx of TS point
    '''
    H = DATA["hessians"]
    coords = DATA["coords"]
    energies = DATA["energies"]
    masses = DATA["masses"] * 1822.888486
    grads = DATA["gradients"]
    ts_idx = int(np.argmax(energies))

    return H, coords, energies, masses, grads, ts_idx

def get_isotope_masses(isotopologue):
    '''
    Method for choosing the substituted atoms
    Output:
        - isotope_masses - {atom number (from 1): mass, amu}
    '''
    m_D = 2.01410178
    if isotopologue == "PhCH2OH":
        isotope_masses = {}
    elif isotopologue == "PhCD2OH":
        isotope_masses = {13: m_D, 14: m_D}
    elif isotopologue == "PhCHDOH_Htr":
        isotope_masses = {14: m_D}
    elif isotopologue == "PhCDHOH_Dtr":
        isotope_masses = {13: m_D}
    return isotope_masses

def get_q_grids(variant, isotopologue):
    '''
    Method for choosing grids of explicit modes
    Output:
        - list of (L_Q, N_Q) in the order of MODES; step = 2 L_Q / (N_Q - 1)
    '''
    q_grids = {                           
        "585": {
            "PhCH2OH":     [(58.8347343292, 47)],
            "PhCD2OH":     [(62.3723916523, 45)],
            "PhCHDOH_Htr": [(61.5691514917, 47)],
            "PhCDHOH_Dtr": [(60.0767558965, 45)],
        },
        "218": {
            "PhCH2OH":     [(129.4860347417, 71)],
            "PhCD2OH":     [(129.8646116035, 65)],
            "PhCHDOH_Htr": [(129.4774436528, 71)],
            "PhCDHOH_Dtr": [(129.8578287860, 65)],
        },
        "585_556": {
            "PhCH2OH":     [(61.0239783547, 39), (58.8347343292, 47)],
            "PhCD2OH":     [(62.0593806522, 41), (62.3723916523, 45)],
            "PhCHDOH_Htr": [(61.4760741916, 39), (61.5691514917, 47)],
            "PhCDHOH_Dtr": [(61.2640351486, 39), (60.0767558965, 45)],
        },
        "3117": {                         
            "PhCH2OH":     [(34.8866651541, 41)],
            "PhCD2OH":     [(37.9296083495, 39)],
            "PhCHDOH_Htr": [(36.4718796968, 37)],
            "PhCDHOH_Dtr": [(35.7492230714, 43)],
        },
        "390": {                         
            "PhCH2OH":     [(78.1362171911, 43)],
            "PhCD2OH":     [(81.8428885190, 41)],
            "PhCHDOH_Htr": [(80.0510208981, 45)],
            "PhCDHOH_Dtr": [(79.9010115074, 41)],
        },
        "585_218": {
            "PhCH2OH":     [(58.8347343292, 47), (129.4860347417, 71)],
            "PhCD2OH":     [(62.3723916523, 45), (129.8646116035, 65)],
            "PhCHDOH_Htr": [(61.5691514917, 47), (129.4774436528, 71)],
            "PhCDHOH_Dtr": [(60.0767558965, 45), (129.8578287860, 65)],
        },
        "585_556_218": {
            "PhCH2OH":     [(61.0239783547, 39), (58.8347343292, 47), (129.4860347417, 71)],
            "PhCD2OH":     [(62.0593806522, 41), (62.3723916523, 45), (129.8646116035, 65)],
            "PhCHDOH_Htr": [(61.4760741916, 39), (61.5691514917, 47), (129.4774436528, 71)],
            "PhCDHOH_Dtr": [(61.2640351486, 39), (60.0767558965, 45), (129.8578287860, 65)],
        },
        "zpve": {
            "PhCH2OH":     [],
            "PhCD2OH":     [],
            "PhCHDOH_Htr": [],
            "PhCDHOH_Dtr": [],
        },
    }
    return q_grids[variant][isotopologue]

def get_mode_sets(variant):
    '''
    Method for listing sets of explicit modes, two lowest modes are excluded
    Output:
        - all_diag: [[3], [4], ..., [47]]
        - all_cross: [[3, 4], [3, 5], ..., [46, 47]], each pair is taken once
    '''
    n_modes = 47
    mode_sets = []
    if variant == "all_diag":
        for i in range(3, n_modes + 1):
            mode_sets.append([i])
    elif variant == "all_cross":
        for i in range(3, n_modes + 1):
            for j in range(i + 1, n_modes + 1):
                mode_sets.append([i, j])
    return mode_sets

def PARAMETERS(variant, isotopologue, modes=None):
    '''
    Method for setting model parameters
    Input:
        - variant - set of explicit modes ("585", "218", "zpve", ...)
        - isotopologue - one of ISOTOPOLOGUES
        - modes - explicit modes, only for "all_diag" and "all_cross" (one of get_mode_sets)
    Output:
        - params - dictionary with parameters
    '''
    params = {}

    # s grid, a.u.
    params["H_S"] = 2.0                       # step
    params["P_REACTANT"] = 500.0              # reactant plateau
    params["P_PRODUCT"] = 1250.0              # product plateau
    params["L_DAMP"] = 70.0                   # damping region of curvature
    params["ETA_CUT"] = 1e-4                  # wall: points with eta <= ETA_CUT are removed
    params["S0"] = 0.0                        # dividing surface
    params["KAPPA_SCALE"] = 1.0               # curvature factor (0 - no curvature)

    # dynamics
    params["T"] = 298.0                       # K
    params["DT"] = 0.5                        # time step, a.u.
    params["T_MAX"] = 32000.0                 # a.u.
    params["T_P_WINDOW"] = (5000.0, 24000.0)  # window for plateau search, a.u.
    params["N_STATES"] = 1500                 # initial number of states for eigsh

    # explicit modes (numbers at TS, from 1) and energy window, cm-1
    if variant == "585":
        params["MODES"] = [12]
        params["E_CUT_CM"] = 10000.0
    elif variant == "218":
        params["MODES"] = [5]
        params["E_CUT_CM"] = 8000.0
    elif variant == "585_556":
        params["MODES"] = [11, 12]
        params["E_CUT_CM"] = 6000.0
    elif variant == "3117":
        params["MODES"] = [41]
        params["E_CUT_CM"] = 10000.0
    elif variant == "390":
        params["MODES"] = [7]
        params["E_CUT_CM"] = 8000.0
    elif variant == "zpve":
        params["MODES"] = []
        params["E_CUT_CM"] = 10000.0
        params["N_STATES"] = 300
    elif variant == "585_218":
        params["MODES"] = [12, 5]
        params["E_CUT_CM"] = 8000.0
    elif variant == "585_556_218":
        params["MODES"] = [11, 12, 5]
        params["E_CUT_CM"] = 6000.0
    elif variant == "all_diag":
        params["MODES"] = modes
        params["E_CUT_CM"] = 5000.0           # barrier top is about 2300 cm-1 above E0
        params["N_STATES"] = 1000
    elif variant == "all_cross":             
        params["MODES"] = modes
        params["E_CUT_CM"] = 6000.0

    params["ISOTOPE_MASSES_AMU"] = get_isotope_masses(isotopologue)
    if variant in ["all_diag", "all_cross"]:
        params["Q_GRIDS"] = None              # build_grid
    else:
        params["Q_GRIDS"] = get_q_grids(variant, isotopologue)
    return params

def isotopologue_masses(masses_nat, params):
    '''
    Method for replacing masses of the substituted atoms
    '''
    masses_iso = masses_nat.copy()
    for atom, mass_amu in params["ISOTOPE_MASSES_AMU"].items():
        masses_iso[atom - 1] = mass_amu * AMU_TO_ME      
    return masses_iso


# =========================
# 2. Alignment and mass-weighting
# =========================
def move_to_cm(geoms, masses, n):
    '''
    Method for moving the center of mass of each geometry to the origin
    '''
    geoms_c = np.zeros_like(geoms)
    for i in range(n):
        cm = masses @ geoms[i] / np.sum(masses)
        geoms_c[i] = geoms[i] - cm
    return geoms_c

def kabsch_rotation(geom_curr, geom_prev, masses):
    '''
    Method for computation of rotation matrix from geom_curr to geom_prev
    '''
    covariance = (masses[:, None] * geom_curr).T @ geom_prev    
    U, S, Vt = np.linalg.svd(covariance)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        raise ValueError("Kabsch: reflection")
    return R

def align_path(coords, Hs, grads, masses, ts_idx):
    '''
    Method for alignment of IRC points: each point is rotated to its neighbour, starting from TS
    '''
    n = len(coords)
    coords_al = [None] * n
    H_al = [None] * n
    grads_al = [None] * n
    coords_c = move_to_cm(coords, masses, n)

    # TS
    H_al[ts_idx] = Hs[ts_idx]
    coords_al[ts_idx] = coords_c[ts_idx]
    grads_al[ts_idx] = grads[ts_idx]

    for i in range(ts_idx + 1, n):
        R = kabsch_rotation(coords_c[i], coords_al[i-1], masses)
        B = np.kron(np.eye(len(masses)), R)
        coords_al[i] = coords_c[i] @ R.T
        H_al[i] = B @ Hs[i] @ B.T
        grads_al[i] = grads[i] @ B.T

    for i in range(ts_idx - 1, -1, -1):
        R = kabsch_rotation(coords_c[i], coords_al[i+1], masses)
        B = np.kron(np.eye(len(masses)), R)
        coords_al[i] = coords_c[i] @ R.T
        H_al[i] = B @ Hs[i] @ B.T
        grads_al[i] = grads[i] @ B.T


    return coords_al, grads_al, H_al

def mass_weight_path(coords, Hs, grads, masses):
    '''
    Method for mass-weighting of coordinates, gradients and hessians
    '''
    H_mw_list = []
    grads_mw_list = []
    coords_mw_list = []

    M_sqrt = np.sqrt(np.repeat(masses,3))
    for p in range(len(coords)):
        coord_mw = np.zeros(3 * len(masses))
        for a in range(len(masses)):
            for k in range(3):
                coord_mw[3 * a + k] = np.sqrt(masses[a]) * coords[p][a, k]
        coords_mw_list.append(coord_mw)


        grad_mw = grads[p] / M_sqrt
        grads_mw_list.append(grad_mw)

        n = len(Hs[p])
        H_mw = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                H_mw[i, j] = Hs[p][i, j] / (M_sqrt[i] * M_sqrt[j])
        H_mw_list.append(H_mw)
    return coords_mw_list, grads_mw_list, H_mw_list

def PREPARE_DATA(coords, Hs, grads, masses, ts_idx):
    '''
    Method for alignment and mass-weighting of the whole path
    '''
    coords_al, grads_al, H_al = align_path(coords, Hs, grads, masses, ts_idx)
    coords_mw_list, grads_mw_list, H_mw_list = mass_weight_path(coords_al, H_al, grads_al, masses)
    return coords_mw_list, grads_mw_list, H_mw_list


# =========================
# 3. Reaction path and transverse modes
# =========================
def build_s(coords, ts_index):
    '''
    Method for building the reaction coordinate, s = 0 at TS
    '''
    n_points = len(coords)
    s = np.zeros(n_points)
    for i in range(1, n_points):
        s[i] = s[i - 1] + np.linalg.norm(coords[i] - coords[i - 1])
    s_ts = s[ts_index]
    for i in range(n_points):
        s[i] = s[i] - s_ts
    return s

def translation_rotation_vectors(x, masses):
    '''
    Method for building translations and rotations in mass-weighted coordinates
    Input:
        - x - mass-weighted geometry (3n), center of mass at the origin
        - masses - atomic masses, m_e
    Output:
        - Q - orthonormal basis (3n, 6)
    '''
    n_atoms = len(masses)
    vectors = np.zeros((3 * n_atoms, 6))
    for a in range(n_atoms):
        sqrt_m = np.sqrt(masses[a])
        r = x[3 * a:3 * a + 3] / sqrt_m
        for k in range(3):
            vectors[3 * a + k, k] = sqrt_m
        vectors[3 * a:3 * a + 3, 3] = sqrt_m * np.cross([1.0, 0.0, 0.0], r)
        vectors[3 * a:3 * a + 3, 4] = sqrt_m * np.cross([0.0, 1.0, 0.0], r)
        vectors[3 * a:3 * a + 3, 5] = sqrt_m * np.cross([0.0, 0.0, 1.0], r)
    Q, _ = np.linalg.qr(vectors)
    return Q

def ts_tangent(x_mw, H_mw, ratio, masses_nat):
    '''
    Method for computation of the tangent at TS: imaginary mode of the H path
    Input:
        - x_mw, H_mw - mass-weighted geometry and hessian of isotopologue
        - ratio - m_iso / m_H for each coordinate
        - masses_nat - masses of PhCH2OH
    Output:
        - t - tangent (not normalized)
    '''
    x_nat = x_mw / np.sqrt(ratio)
    H_nat = H_mw * np.sqrt(np.outer(ratio, ratio))

    TR = translation_rotation_vectors(x_nat, masses_nat)
    P = np.eye(len(ratio)) - TR @ TR.T
    w, v = np.linalg.eigh(P @ H_nat @ P)

    t = np.sqrt(ratio) * v[:, 0]
    return t

def path_tangents(coords_mw_list, grads_mw_list, H_mw_list, masses, ts_idx, masses_nat):
    '''
    Method for computation of unit tangents along IRC
    Input:
        - coords_mw_list, grads_mw_list, H_mw_list - mass-weighted path
        - masses - masses of isotopologue
        - ts_idx - idx of TS point
        - masses_nat - masses of PhCH2OH
    Output:
        - tangents - list of unit vectors (3n), from reactants to products
    '''
    ratio = np.repeat(masses / masses_nat, 3)
    n = len(coords_mw_list)
    tangents = []

    for i in range(n):
        if i == ts_idx:
            t = ts_tangent(coords_mw_list[i], H_mw_list[i], ratio, masses_nat)
        else:
            t = ratio * grads_mw_list[i]      

        TR = translation_rotation_vectors(coords_mw_list[i], masses)
        t = t - TR @ (TR.T @ t)
        t = t / np.linalg.norm(t)

        i_next = min(i + 1, n - 1)
        i_prev = max(i - 1, 0)
        dx = coords_mw_list[i_next] - coords_mw_list[i_prev]
        if t @ dx < 0:
            t = -t

        tangents.append(t)
    return tangents

def path_tangents_geometric(coords_mw_list, s):
    '''
    Method for computation of tangents from geometry only: x(s) is a cubic spline, t = x'(s) / |x'(s)|
    (for comparison, the model uses path_tangents)
    '''
    n = len(coords_mw_list)
    x_table = np.zeros((n, len(coords_mw_list[0])))
    for i in range(n):
        x_table[i] = coords_mw_list[i]
    spline = CubicSpline(s, x_table)
    tangents = []
    for i in range(n):
        dx_ds = spline(s[i], 1)
        tangents.append(dx_ds / np.linalg.norm(dx_ds))
    return tangents

def ort_lowdin(e):
    '''
    Method for Lowdin orthonormalization: e S^(-1/2), S = e^T e
    '''
    S = e.T @ e
    sigma, U = np.linalg.eigh(S)
    S_inv_sqrt = U @ np.diag(1.0 / np.sqrt(sigma)) @ U.T
    return e @ S_inv_sqrt

def removed_space(t, trrot): #my
    '''
    Method for building the space removed from transverse modes
    Input:
        - t - unit tangent (3n)
        - trrot - translations and rotations (3n, 6)
    Output:
        - orthonormal basis (3n, 7)
    '''
    t_ort = t - trrot @ (trrot.T @ t)
    t_ort = t_ort / np.linalg.norm(t_ort)
    return np.column_stack([trrot, t_ort])

def force_const_aligned(Hess_mw, tangents, ts_index, x_mw, masses): 
    '''
    Method for building the diabatic basis of transverse modes along the path:
    eigenvectors at TS, then parallel transport to both ends
    Input:
        - Hess_mw - list of mass-weighted hessians
        - tangents - list of unit tangents
        - ts_index - idx of TS point
        - x_mw - list of mass-weighted geometries
        - masses - atomic masses
    Output:
        - nu_ts - eigenvalues at TS (3n-7), omega^2
        - e_list - transverse modes at each point (3n, 3n-7)
        - K_list - force constants K = e^T H e at each point
    '''
    n = len(Hess_mw[ts_index])
    n_points = len(Hess_mw)
    trrot = translation_rotation_vectors(x_mw[ts_index], masses)
    rem_vec = removed_space(tangents[ts_index], trrot)
    P = np.eye(n) - rem_vec @ rem_vec.T                 

    K = P.T @ Hess_mw[ts_index] @ P
    nu, E = np.linalg.eigh(K)

    nu_kept = []
    E_kept = []
    for k in range(n):
        share_removed = np.sum((rem_vec.T @ E[:, k]) ** 2)
        if share_removed < 0.5:                             
            nu_kept.append(nu[k])
            E_kept.append(E[:, k])
    nu_ts = np.array(nu_kept)
    E_ts = np.column_stack(E_kept)

    e_list = [None] * n_points
    K_list = [None] * n_points
    e_list[ts_index] = E_ts
    K_list[ts_index] = E_ts.T @ Hess_mw[ts_index] @ E_ts

    # TS -> products (r001, r002, ...): neighbour is i - 1
    for i in range(ts_index + 1, n_points):
        Q = translation_rotation_vectors(x_mw[i], masses)
        rem_vec = removed_space(tangents[i], Q)
        e_t_q = e_list[i - 1] - rem_vec @ (rem_vec.T @ e_list[i - 1])
        e = ort_lowdin(e_t_q)
        e_list[i] = e
        K_list[i] = e.T @ Hess_mw[i] @ e

    # TS -> reactants (f001, f002, ...): neighbour is i + 1
    for i in range(ts_index - 1, -1, -1):
        Q = translation_rotation_vectors(x_mw[i], masses)
        rem_vec = removed_space(tangents[i], Q)
        e_t_q = e_list[i + 1] - rem_vec @ (rem_vec.T @ e_list[i + 1])
        e = ort_lowdin(e_t_q)
        e_list[i] = e
        K_list[i] = e.T @ Hess_mw[i] @ e

    return nu_ts, e_list, K_list

def reorder_modes(e_list, K_list, explicit_modes):
    '''
    Method for moving explicit modes (numbers from 1) to the beginning, bath modes follow them
    '''
    n_modes = e_list[0].shape[1]
    order = []
    for k in explicit_modes:
        order.append(k - 1)
    for k in range(n_modes):
        if k not in order:
            order.append(k)
    e_ordered_list = []
    K_ordered_list = []
    for i in range(len(e_list)):
        e_ordered_list.append(e_list[i][:, order])
        K_ordered_list.append(K_list[i][np.ix_(order, order)])
    return e_ordered_list, K_ordered_list

def curvature_from_tangents(tangents, s, e_explicit_list): #my
    '''
    Method for computation of path curvature along explicit modes: kappa_k = e_k * dt/ds
    Output:
        - kappa_list - list of arrays (n_explicit)
    '''
    n = len(s)
    kappa_list = []
    for i in range(n):
        if i == 0:
            dt_ds = (tangents[1] - tangents[0]) / (s[1] - s[0])
        elif i == n - 1:
            dt_ds = (tangents[n - 1] - tangents[n - 2]) / (s[n - 1] - s[n - 2])
        else:
            dt_ds = (tangents[i + 1] - tangents[i - 1]) / (s[i + 1] - s[i - 1])
        m = e_explicit_list[i].shape[1]
        kappa = np.zeros(m)
        for j in range(m):
            kappa[j] = e_explicit_list[i][:, j] @ dt_ds
        kappa_list.append(kappa)
    return kappa_list

def bath_zpe(K_ordered_list, n_explicit): #my
    '''
    Method for computation of bath ZPE: 1/2 Tr sqrt(K) - 1/2 Tr sqrt(K_AA),
    negative eigenvalues are replaced with 0
    Output:
        - zpe - array (n_points), Hartree
    '''
    zpe = np.zeros(len(K_ordered_list))
    for i in range(len(K_ordered_list)):
        K = K_ordered_list[i]
        w_all = np.linalg.eigvalsh(K)
        w_explicit = np.linalg.eigvalsh(K[:n_explicit, :n_explicit])
        zpe[i] = 0.5 * np.sum(np.sqrt(np.maximum(w_all, 0.0))) - 0.5 * np.sum(np.sqrt(np.maximum(w_explicit, 0.0)))
    return zpe


# =========================
# 4. Grids
# =========================
def smoothstep_down(u):
    '''
    Damping function: 1 at u <= 0, 0 at u >= 1
    '''
    if u <= 0.0:
        return 1.0
    if u >= 1.0:
        return 0.0
    return 1.0 - 10.0 * u ** 3 + 15.0 * u ** 4 - 6.0 * u ** 5

def damp_curvature(x, s_first, s_last, L_damp):
    '''
    Method for damping of curvature near both ends of IRC
    Output:
        - f - factor from 0 (end of IRC) to 1 (further than L_damp from the end)
    '''
    s_in = s_first + L_damp
    s_out = s_last - L_damp
    f = 1.0
    if x < s_in:
        f = smoothstep_down((s_in - x) / L_damp)
    if x > s_out:
        f = smoothstep_down((x - s_out) / L_damp)
    return f

def q_grids_by_rule(K_AA_grid):
    '''
    Method for building grids of explicit modes from their force constants (the same rule as in get_q_grids)
        L_Q = 4 max sigma_T,  step <= 0.3 min sigma_0,  T = 298.15 K
    Output:
        - q_grids - list of grids of explicit modes
    '''
    beta = 1.0 / (kB * 298.15)
    q_grids = []
    for j in range(K_AA_grid.shape[1]):
        omega = np.sqrt(K_AA_grid[:, j, j])
        sigma_0 = np.sqrt(0.5 / omega)
        sigma_T = sigma_0 * np.sqrt(1.0 / np.tanh(0.5 * beta * omega))

        L_Q = 4.0 * np.max(sigma_T)
        n_half = int(np.ceil(L_Q / (0.3 * np.min(sigma_0))))
        q_grids.append(np.linspace(-L_Q, L_Q, 2 * n_half + 1))
    return q_grids

def build_grid(s, E_total, K_AA_list, kappa_list, params):
    '''
    Method for building the grid: reactant plateau | IRC | product plateau
    Input:
        - s - reaction coordinate at IRC points
        - E_total - energy + bath ZPE at IRC points
        - K_AA_list, kappa_list - force constants and curvature of explicit modes
        - params - model parameters
    Output:
        - s_grid, E_grid, K_AA_grid, kappa_grid - values on the s grid
        - q_grids - list of grids of explicit modes
    '''
    E_spline = CubicSpline(s, E_total)
    K_spline = CubicSpline(s, np.array(K_AA_list))
    kappa_spline = CubicSpline(s, np.array(kappa_list))

    s_start = s[0] - params["P_REACTANT"]
    s_end = s[-1] + params["P_PRODUCT"]
    n_s = int(round((s_end - s_start) / params["H_S"])) + 1
    s_grid = np.linspace(s_start, s_end, n_s)

    n_explicit = len(kappa_list[0])
    E_grid = np.zeros(n_s)
    K_AA_grid = np.zeros((n_s, n_explicit, n_explicit))
    kappa_grid = np.zeros((n_s, n_explicit))

    for i in range(n_s):
        x = s_grid[i]
        if x < s[0]:
            E_grid[i] = E_total[0]
            K_AA_grid[i] = K_AA_list[0]
        elif x > s[-1]:
            E_grid[i] = E_total[-1]
            K_AA_grid[i] = K_AA_list[-1]
        else:                                         # IRC
            E_grid[i] = E_spline(x)
            K_AA_grid[i] = K_spline(x)
            kappa_grid[i] = kappa_spline(x) * damp_curvature(x, s[0], s[-1], params["L_DAMP"])

    if params["Q_GRIDS"] is None:
        q_grids = q_grids_by_rule(K_AA_grid)
    else:
        q_grids = []
        for L_Q, N_Q in params["Q_GRIDS"]:
            q_grids.append(np.linspace(-L_Q, L_Q, N_Q))

    return s_grid, E_grid, K_AA_grid, kappa_grid, q_grids

def PES_GRID(coords_mw_list, grads_mw_list, H_mw_list, masses, ts_idx, masses_nat, params, energies):
    '''
    Method for building the model potential and curvature on the grid
    Output:
        - grid - dictionary with grids
    '''
    modes = params["MODES"]
    n_explicit = len(modes)

    s = build_s(coords_mw_list, ts_idx)
    tangents = path_tangents(coords_mw_list, grads_mw_list, H_mw_list, masses, ts_idx, masses_nat)
    nu_ts, e_list, K_list = force_const_aligned(H_mw_list, tangents, ts_idx, coords_mw_list, masses)
    e_ordered_list, K_ordered_list = reorder_modes(e_list, K_list, modes)

    e_explicit_list = []
    K_AA_list = []
    for i in range(len(s)):
        e_explicit_list.append(e_ordered_list[i][:, 0:n_explicit])
        K_AA_list.append(K_ordered_list[i][0:n_explicit, 0:n_explicit])

    kappa_list = curvature_from_tangents(tangents, s, e_explicit_list)
    for i in range(len(kappa_list)):
        kappa_list[i] = kappa_list[i] * params["KAPPA_SCALE"]

    zpe_bath = bath_zpe(K_ordered_list, n_explicit)
    E_total = energies + zpe_bath
    E_total = E_total - E_total[0]

    s_grid, E_grid, K_AA_grid, kappa_grid, q_grids = build_grid(s, E_total, K_AA_list, kappa_list, params)

    grid = {}
    grid["s_grid"] = s_grid
    grid["E_grid"] = E_grid
    grid["K_AA_grid"] = K_AA_grid
    grid["kappa_grid"] = kappa_grid
    grid["q_grids"] = q_grids
    grid["s_first"] = s[0]
    grid["zpe_bath_first"] = zpe_bath[0]
    grid["nu_explicit"] = nu_ts[np.array(modes, dtype=int) - 1]
    return grid

def GRID_FOR_ISOTOPOLOGUE(DATA, params):
    '''
    Method for preparation of the grid for one isotopologue
    Input:
        - DATA - opened data.npz
        - params - model parameters of this isotopologue
    Output:
        - grid - dictionary with grids
    '''
    H, coords, energies, masses_nat, grads, ts_idx = READ_DATA(DATA)
    masses = isotopologue_masses(masses_nat, params)
    coords_mw_list, grads_mw_list, H_mw_list = PREPARE_DATA(coords, H, grads, masses, ts_idx)
    grid = PES_GRID(coords_mw_list, grads_mw_list, H_mw_list, masses, ts_idx, masses_nat, params, energies)
    return grid


# =========================
# 5. Hamiltonian
# =========================
def V_operator(K_AA_grids, q_grids, E_total, n_explicit, s_grids): 
    '''
    Method for computation of potential V(s, Q) = E_total(s) + 1/2 Q^T K_AA(s) Q
    Output:
        - V - array (n_s, n_q1, ..., n_qn), Hartree
    '''
    a = len(s_grids)

    if n_explicit == 0:
        V = np.zeros(a)
        for i in range(a):
            V[i] = E_total[i]

    elif n_explicit == 1:
        b = len(q_grids[0])
        V = np.zeros((a, b))
        for i in range(a):
            K_AA = K_AA_grids[i]
            for j in range(b):
                Q_2 = np.ones((1, 1))
                Q_2[:, 0] *= q_grids[0][j]
                Q_2[0, :] *= q_grids[0][j]
                V[i, j] = E_total[i] + 0.5 * np.sum(K_AA * Q_2)

    elif n_explicit == 2:
        b = len(q_grids[0])
        c = len(q_grids[1])
        V = np.zeros((a, b, c), dtype=np.float64)
        for i in range(a):
            K_AA = K_AA_grids[i]
            for j in range(b):
                for k in range(c):
                    Q_2 = np.ones((2, 2))
                    Q_2[:, 0] *= q_grids[0][j]
                    Q_2[0, :] *= q_grids[0][j]
                    Q_2[:, 1] *= q_grids[1][k]
                    Q_2[1, :] *= q_grids[1][k]
                    V[i, j, k] = E_total[i] + 0.5 * np.sum(K_AA * Q_2)

    elif n_explicit == 3:
        b = len(q_grids[0])
        c = len(q_grids[1])
        d = len(q_grids[2])
        V = np.zeros((a, b, c, d))
        for i in range(a):
            K_AA = K_AA_grids[i]
            for j in range(b):
                for k in range(c):
                    for l in range(d):
                        Q_2 = np.ones((3, 3))
                        Q_2[:, 0] *= q_grids[0][j]
                        Q_2[0, :] *= q_grids[0][j]
                        Q_2[:, 1] *= q_grids[1][k]
                        Q_2[1, :] *= q_grids[1][k]
                        Q_2[:, 2] *= q_grids[2][l]
                        Q_2[2, :] *= q_grids[2][l]
                        V[i, j, k, l] = E_total[i] + 0.5 * np.sum(K_AA * Q_2)

    return V

def eta_build(kappa_grids, q_grids, s_grid, n_explicit):
    '''
    Method for computation of eta(s, Q) = 1 - sum_j kappa_j(s) Q_j
    Output:
        - eta - array (n_s, n_q1, ..., n_qn)
    '''
    if n_explicit == 0:
        eta = np.ones(len(s_grid), dtype = np.float64)
    elif n_explicit == 1:
        a = len(s_grid)
        b = len(q_grids[0])
        eta = np.zeros((a, b), dtype = np.float64)
        for i in range(a):
            for j in range(b):
                eta[i,j] = 1.0 - kappa_grids[i][0] * q_grids[0][j]
    elif n_explicit == 2:
        a = len(s_grid)
        b = len(q_grids[0])
        c = len(q_grids[1])
        eta = np.zeros((a, b, c), dtype = np.float64)
        for i in range(a):
            for j in range(b):
                for k in range(c):
                    eta[i,j,k] = 1.0 - kappa_grids[i][0] * q_grids[0][j] - kappa_grids[i][1] * q_grids[1][k]
    elif n_explicit == 3:
        a = len(s_grid)
        b = len(q_grids[0])
        c = len(q_grids[1])
        d = len(q_grids[2])
        eta = np.zeros((a, b, c, d), dtype = np.float64)
        for i in range(a):
            for j in range(b):
                for k in range(c):
                    for l in range(d):
                        eta[i,j,k,l] = 1.0 - kappa_grids[i][0] * q_grids[0][j] - kappa_grids[i][1] * q_grids[1][k] - kappa_grids[i][2] * q_grids[2][l]

    return eta

def kinetic_axis(f, eta, kept, dx):
    '''
    Method for computation of kinetic operator elements along one axis (the first axis of arrays)
        d_i+1/2 = f_i+1/2 (psi_i+1 - psi_i) / dx,  f_i+1/2 = (f_i + f_i+1) / 2
        K_ii   = hbar^2 / (2 eta_i dx^2) (f_i+1/2 + f_i-1/2)
        K_ii+1 = -hbar^2 / (2 dx^2 sqrt(eta_i eta_i+1)) f_i+1/2
    Input:
        - f - 1/eta for the s axis, eta for the Q axis
        - eta - metric factor
        - kept - True for points inside the wall
        - dx - grid step
    Output:
        - K_main - main diagonal
        - K_off - off diagonal, element between the points i and i+1 (0 at the last point)
    '''
    h_bar = 1.0

    f_mid = (f[:-1] + f[1:]) / 2
    f_mid = np.where(kept[1:], f_mid, f[:-1])
    f_mid = np.where(kept[:-1], f_mid, f[1:])

    f_right = np.concatenate([f_mid, f[-1:]])
    f_left = np.concatenate([f[:1], f_mid])

    K_main = h_bar**2 / (2 * eta * dx**2) * (f_right + f_left)
    K_off = np.zeros(f.shape)
    K_off[:-1] = - h_bar**2 / (2 * dx**2 * np.sqrt(eta[:-1] * eta[1:])) * f_mid
    return K_main, K_off

def kinetic_operator(s_grid, q_grids, eta, n_explicit, eta_cut): 
    '''
    Method for computation of kinetic operator elements on the full grid
        T = -1/2 eta^(-1/2) [ d_s (1/eta) d_s + sum_j d_Qj eta d_Qj ] eta^(-1/2)
    Input:
        - s_grid - reaction coordinate grid
        - q_grids - list of grids of explicit modes
        - eta - array (n_s, n_q1, ..., n_qn)
        - n_explicit - number of explicit modes
        - eta_cut - points with eta <= eta_cut are behind the wall
    Output:
        - main_diag - main diagonal, array (n_s, n_q1, ..., n_qn), Hartree
        - off_diags - list of off diagonals, one for each axis (s, Q1, ...)
    '''
    kept = eta > eta_cut
    eta = np.where(kept, eta, 1.0)

    # s
    ds = s_grid[1] - s_grid[0]
    main_diag, K_off = kinetic_axis(1 / eta, eta, kept, ds)
    off_diags = [K_off]

    # Q1, Q2, ...
    for j in range(n_explicit):
        dq = q_grids[j][1] - q_grids[j][0]
        eta_q = np.moveaxis(eta, j + 1, 0)
        kept_q = np.moveaxis(kept, j + 1, 0)
        K_main, K_off = kinetic_axis(eta_q, eta_q, kept_q, dq)
        main_diag = main_diag + np.moveaxis(K_main, 0, j + 1)
        off_diags.append(np.moveaxis(K_off, 0, j + 1))

    return main_diag, off_diags

def Hamiltonian(s_grid, q_grids, kappa_grids, n_explicit, K_AA_grids, E_total, eta_cut): 
    '''
    Method for hamiltonian operator matrix formation, H = T + V
    Output:
        - H - sparse matrix (n_kept, n_kept), Hartree
        - kept - bool array (n_s, n_q1, ..., n_qn), True - point is in the matrix
    '''
    eta = eta_build(kappa_grids, q_grids, s_grid, n_explicit)
    main_diag, off_diags = kinetic_operator(s_grid, q_grids, eta, n_explicit, eta_cut)
    V = V_operator(K_AA_grids, q_grids, E_total, n_explicit, s_grid)

    N = eta.size
    H = diags((main_diag + V).ravel())
    stride = N
    for i in range(len(off_diags)):
        stride = stride // eta.shape[i]
        off = off_diags[i].ravel()[:N - stride]
        H = H + diags([off, off], [-stride, stride])

    kept = eta > eta_cut
    kept_index = np.flatnonzero(kept.ravel())
    H = H.tocsr()[kept_index, :][:, kept_index]
    return H, kept
# Old methods for hamiltonian
def kinetic_operator_old(s_grid, q_grids, kappa_grids, n_explicit, eta_cut):
  
    h_bar = 1.0
    eta = eta_build(kappa_grids, q_grids, s_grid, n_explicit)
    kept = eta >= eta_cut                   
    eta_s = np.where(kept, eta, 1.0)         
    eta_sqrt = np.sqrt(eta_s)
    eta_inv = 1 / eta_s

    if n_explicit == 0:
        # η = 1: T = −½ d²/ds²
        a = len(s_grid)
        ds = s_grid[1] - s_grid[0]
        main_diag = np.zeros(a, dtype=np.float64)
        for i in range(a):
            main_diag[i] = (h_bar**2) / ds**2
        off_diag = np.zeros(a - 1, dtype=np.float64)
        for i in range(a - 1):
            off_diag[i] = - (h_bar**2) / (2 * ds**2)
        kin = diags([off_diag, main_diag, off_diag], [-1, 0, 1]).tocsr()
    elif n_explicit == 1:
        a = len(s_grid)
        b = len(q_grids[0])
        N = a * b
       
        stride_s = b
        stride_q1 = 1

      
        both_s = kept[:-1, :] & kept[1:, :]
        inv_eta_mid_s = (1/ (eta_s[:-1, :] + 1e-16) + 1 / (eta_s[1:, :] + 1e-16)) / 2
        inv_eta_mid_s = np.where(both_s, inv_eta_mid_s, 1 / np.maximum(np.maximum(eta[:-1, :], eta[1:, :]), eta_cut))
        both_q1 = kept[:, :-1] & kept[:, 1:]
        eta_mid_q1 = (eta[:, :-1] + eta[:, 1:]) / 2
        eta_mid_q1 = np.where(both_q1, eta_mid_q1, np.maximum(np.maximum(eta[:, :-1], eta[:, 1:]), eta_cut))

        # s
        ds = s_grid[1] - s_grid[0]
        coeff_s = - ((h_bar**2) / (2 * ds**2)) * eta_inv         
        main_diag_s = np.zeros((a, b), dtype=np.float64)
        main_diag_s[1:-1, :] = -(inv_eta_mid_s[:-1, :] + inv_eta_mid_s[1:, :])  
        main_diag_s[0, :] = -(eta_inv[0, :] + inv_eta_mid_s[0, :])              
        main_diag_s[-1, :] = -(inv_eta_mid_s[-1, :] + eta_inv[-1, :])
        off_diag_s = np.zeros((a, b), dtype=np.float64)
        off_diag_s[:-1, :] = - ((h_bar**2) / (2 * ds**2)) * inv_eta_mid_s / (eta_sqrt[:-1, :] * eta_sqrt[1:, :] + 1e-16)
        off_s = off_diag_s.ravel()[:N - stride_s]
        kin_s = diags([off_s, (coeff_s * main_diag_s).ravel(), off_s], [-stride_s, 0, stride_s])   

        # Q1
        dq1 = q_grids[0][1] - q_grids[0][0]
        coeff_q1 = - ((h_bar**2) / (2 * dq1**2)) * eta_inv
        main_diag_q1 = np.zeros((a, b), dtype=np.float64)
        main_diag_q1[:, 1:-1] = -(eta_mid_q1[:, :-1] + eta_mid_q1[:, 1:])
        main_diag_q1[:, 0] = -(eta_s[:, 0] + eta_mid_q1[:, 0])
        main_diag_q1[:, -1] = -(eta_mid_q1[:, -1] + eta_s[:, -1])
        off_diag_q1 = np.zeros((a, b), dtype=np.float64)
        off_diag_q1[:, :-1] = - ((h_bar**2) / (2 * dq1**2)) * eta_mid_q1 / (eta_sqrt[:, :-1] * eta_sqrt[:, 1:] + 1e-16)
        off_q1 = off_diag_q1.ravel()[:N - stride_q1]
         
        kin_q1 = diags([off_q1, (coeff_q1 * main_diag_q1).ravel(), off_q1], [-stride_q1, 0, stride_q1])

        kin = (kin_s + kin_q1).tocsr()
    elif n_explicit == 2:
        a = len(s_grid)
        b = len(q_grids[0])
        c = len(q_grids[1])
        N = a * b * c
        
        stride_s = b * c
        stride_q1 = c
        stride_q2 = 1

       
        both_s = kept[:-1, :, :] & kept[1:, :, :]
        inv_eta_mid_s = (1/ (eta_s[:-1, :, :] + 1e-16) + 1 / (eta_s[1:, :, :] + 1e-16)) / 2
        inv_eta_mid_s = np.where(both_s, inv_eta_mid_s, 1 / np.maximum(np.maximum(eta[:-1, :, :], eta[1:, :, :]), eta_cut))
        both_q1 = kept[:, :-1, :] & kept[:, 1:, :]
        eta_mid_q1 = (eta[:, :-1, :] + eta[:, 1:, :]) / 2
        eta_mid_q1 = np.where(both_q1, eta_mid_q1, np.maximum(np.maximum(eta[:, :-1, :], eta[:, 1:, :]), eta_cut))
        both_q2 = kept[:, :, :-1] & kept[:, :, 1:]
        eta_mid_q2 = (eta[:, :, :-1] + eta[:, :, 1:]) / 2
        eta_mid_q2 = np.where(both_q2, eta_mid_q2, np.maximum(np.maximum(eta[:, :, :-1], eta[:, :, 1:]), eta_cut))

        ds = s_grid[1] - s_grid[0]
        coeff_s = - ((h_bar**2) / (2 * ds**2)) * eta_inv
        main_diag_s = np.zeros((a, b, c), dtype=np.float64)
        main_diag_s[1:-1, :, :] = -(inv_eta_mid_s[:-1, :, :] + inv_eta_mid_s[1:, :, :])
        main_diag_s[0, :, :] = -(eta_inv[0, :, :] + inv_eta_mid_s[0, :, :])
        main_diag_s[-1, :, :] = -(inv_eta_mid_s[-1, :, :] + eta_inv[-1, :, :])
        off_diag_s = np.zeros((a, b, c), dtype=np.float64)
        off_diag_s[:-1, :, :] = - ((h_bar**2) / (2 * ds**2)) * inv_eta_mid_s / (eta_sqrt[:-1, :, :] * eta_sqrt[1:, :, :])
        off_s = off_diag_s.ravel()[:N - stride_s]
        kin_s = diags([off_s, (coeff_s * main_diag_s).ravel(), off_s], [-stride_s, 0, stride_s])
        del(coeff_s, main_diag_s, off_diag_s, off_s)


        dq1 = q_grids[0][1] - q_grids[0][0]
        coeff_q1 = - ((h_bar**2) / (2 * dq1**2)) * eta_inv
        main_diag_q1 = np.zeros((a, b, c), dtype=np.float64)
        main_diag_q1[:, 1:-1, :] = -(eta_mid_q1[:, :-1, :] + eta_mid_q1[:, 1:, :])
        main_diag_q1[:, 0, :] = -(eta_s[:, 0, :] + eta_mid_q1[:, 0, :])
        main_diag_q1[:, -1, :] = -(eta_mid_q1[:, -1, :] + eta_s[:, -1, :])
        off_diag_q1 = np.zeros((a, b, c), dtype=np.float64)
        off_diag_q1[:, :-1, :] = - ((h_bar**2) / (2 * dq1**2)) * eta_mid_q1 / (eta_sqrt[:, :-1, :] * eta_sqrt[:, 1:, :])
        off_q1 = off_diag_q1.ravel()[:N - stride_q1]
        kin_q1 = diags([off_q1, (coeff_q1 * main_diag_q1).ravel(), off_q1], [-stride_q1, 0, stride_q1])
        del(coeff_q1, main_diag_q1, off_diag_q1, off_q1)


        dq2 = q_grids[1][1] - q_grids[1][0]
        coeff_q2 = - ((h_bar**2) / (2 * dq2**2)) * eta_inv
        main_diag_q2 = np.zeros((a, b, c), dtype=np.float64)
        main_diag_q2[:, :, 1:-1] = -(eta_mid_q2[:, :, :-1] + eta_mid_q2[:, :, 1:])
        main_diag_q2[:, :, 0] = -(eta_s[:, :, 0] + eta_mid_q2[:, :, 0])
        main_diag_q2[:, :, -1] = -(eta_mid_q2[:, :, -1] + eta_s[:, :, -1])
        off_diag_q2 = np.zeros((a, b, c), dtype=np.float64)
        off_diag_q2[:, :, :-1] = - ((h_bar**2) / (2 * dq2**2)) * eta_mid_q2 / (eta_sqrt[:, :, :-1] * eta_sqrt[:, :, 1:])
        off_q2 = off_diag_q2.ravel()[:N - stride_q2]
        kin_q2 = diags([off_q2, (coeff_q2 * main_diag_q2).ravel(), off_q2], [-stride_q2, 0, stride_q2])
        del(coeff_q2, main_diag_q2, off_diag_q2, off_q2)

        kin = (kin_s + kin_q1 + kin_q2).tocsr()
    elif n_explicit == 3:
        a = len(s_grid)
        b = len(q_grids[0])
        c = len(q_grids[1])
        d = len(q_grids[2])
        N = a * b * c * d
        stride_s = b * c * d
        stride_q1 = c * d
        stride_q2 = d
        stride_q3 = 1

        # eta at the half points between neighbours along each axis
        # link to a removed node (eta < eta_cut): eta of the kept node (max of the two, not below eta_cut)
        mid_s = (eta[:-1, :, :, :] + eta[1:, :, :, :] + 1e-16) / 2
        both_s = kept[:-1, :, :, :] & kept[1:, :, :, :]
        inv_eta_mid_s = (1/ (eta_s[:-1, :, :, :] + 1e-16) + 1 / (eta_s[1:, :, :, :] + 1e-16)) / 2
        inv_eta_mid_s = np.where(both_s, inv_eta_mid_s, 1 / np.maximum(np.maximum(eta[:-1, :, :, :], eta[1:, :, :, :]), eta_cut))
        both_q1 = kept[:, :-1, :, :] & kept[:, 1:, :, :]
        eta_mid_q1 = (eta[:, :-1, :, :] + eta[:, 1:, :, :]) / 2
        eta_mid_q1 = np.where(both_q1, eta_mid_q1, np.maximum(np.maximum(eta[:, :-1, :, :], eta[:, 1:, :, :]), eta_cut))
        both_q2 = kept[:, :, :-1, :] & kept[:, :, 1:, :]
        eta_mid_q2 = (eta[:, :, :-1, :] + eta[:, :, 1:, :]) / 2
        eta_mid_q2 = np.where(both_q2, eta_mid_q2, np.maximum(np.maximum(eta[:, :, :-1, :], eta[:, :, 1:, :]), eta_cut))
        both_q3 = kept[:, :, :, :-1] & kept[:, :, :, 1:]
        eta_mid_q3 = (eta[:, :, :, :-1] + eta[:, :, :, 1:]) / 2
        eta_mid_q3 = np.where(both_q3, eta_mid_q3, np.maximum(np.maximum(eta[:, :, :, :-1], eta[:, :, :, 1:]), eta_cut))

        # s
        ds = s_grid[1] - s_grid[0]
        coeff_s = - ((h_bar**2) / (2 * ds**2)) * eta_inv
        main_diag_s = np.zeros((a, b, c, d), dtype=np.float64)
        main_diag_s[1:-1, :, :, :] = -(inv_eta_mid_s[:-1, :, :, :] + inv_eta_mid_s[1:, :, :, :])
        main_diag_s[0, :, :, :] = -(eta_inv[0, :, :, :] + inv_eta_mid_s[0, :, :, :])
        main_diag_s[-1, :, :, :] = -(inv_eta_mid_s[-1, :, :, :] + eta_inv[-1, :, :, :])
        off_diag_s = np.zeros((a, b, c, d))
        off_diag_s[:-1, :, :, :] = - ((h_bar**2) / (2 * ds**2)) * inv_eta_mid_s / (eta_sqrt[:-1, :, :, :] * eta_sqrt[1:, :, :, :] + 1e-16)
        off_s = off_diag_s.ravel()[:N - stride_s]
        kin_s = diags([off_s, (coeff_s * main_diag_s).ravel(), off_s], [-stride_s, 0, stride_s])

        # Q1
        dq1 = q_grids[0][1] - q_grids[0][0]
        coeff_q1 = - ((h_bar**2) / (2 * dq1**2)) * eta_inv
        main_diag_q1 = np.zeros((a, b, c, d), dtype=np.float64)
        main_diag_q1[:, 1:-1, :, :] = -(eta_mid_q1[:, :-1, :, :] + eta_mid_q1[:, 1:, :, :])
        main_diag_q1[:, 0, :, :] = -(eta_s[:, 0, :, :] + eta_mid_q1[:, 0, :, :])
        main_diag_q1[:, -1, :, :] = -(eta_mid_q1[:, -1, :, :] + eta_s[:, -1, :, :])
        off_diag_q1 = np.zeros((a, b, c, d))
        off_diag_q1[:, :-1, :, :] = - ((h_bar**2) / (2 * dq1**2)) * eta_mid_q1 / (eta_sqrt[:, :-1, :, :] * eta_sqrt[:, 1:, :, :] + 1e-16)
        off_q1 = off_diag_q1.ravel()[:N - stride_q1]
        kin_q1 = diags([off_q1, (coeff_q1 * main_diag_q1).ravel(), off_q1], [-stride_q1, 0, stride_q1])

        # Q2
        dq2 = q_grids[1][1] - q_grids[1][0]
        coeff_q2 = - ((h_bar**2) / (2 * dq2**2)) * eta_inv
        main_diag_q2 = np.zeros((a, b, c, d), dtype=np.float64)
        main_diag_q2[:, :, 1:-1, :] = -(eta_mid_q2[:, :, :-1, :] + eta_mid_q2[:, :, 1:, :])
        main_diag_q2[:, :, 0, :] = -(eta_s[:, :, 0, :] + eta_mid_q2[:, :, 0, :])
        main_diag_q2[:, :, -1, :] = -(eta_mid_q2[:, :, -1, :] + eta_s[:, :, -1, :])
        off_diag_q2 = np.zeros((a, b, c, d))
        off_diag_q2[:, :, :-1, :] = - ((h_bar**2) / (2 * dq2**2)) * eta_mid_q2 / (eta_sqrt[:, :, :-1, :] * eta_sqrt[:, :, 1:, :] + 1e-16)
        off_q2 = off_diag_q2.ravel()[:N - stride_q2]
        kin_q2 = diags([off_q2, (coeff_q2 * main_diag_q2).ravel(), off_q2], [-stride_q2, 0, stride_q2])

        # Q3
        dq3 = q_grids[2][1] - q_grids[2][0]
        coeff_q3 = - ((h_bar**2) / (2 * dq3**2)) * eta_inv
        main_diag_q3 = np.zeros((a, b, c, d), dtype=np.float64)
        main_diag_q3[:, :, :, 1:-1] = -(eta_mid_q3[:, :, :, :-1] + eta_mid_q3[:, :, :, 1:])
        main_diag_q3[:, :, :, 0] = -(eta_s[:, :, :, 0] + eta_mid_q3[:, :, :, 0])
        main_diag_q3[:, :, :, -1] = -(eta_mid_q3[:, :, :, -1] + eta_s[:, :, :, -1])
        off_diag_q3 = np.zeros((a, b, c, d))
        off_diag_q3[:, :, :, :-1] = - ((h_bar**2) / (2 * dq3**2)) * eta_mid_q3 / (eta_sqrt[:, :, :, :-1] * eta_sqrt[:, :, :, 1:] + 1e-16)
        off_q3 = off_diag_q3.ravel()[:N - stride_q3]
        kin_q3 = diags([off_q3, (coeff_q3 * main_diag_q3).ravel(), off_q3], [-stride_q3, 0, stride_q3])

        kin = (kin_s + kin_q1 + kin_q2 + kin_q3).tocsr()
    
    kept_index = np.flatnonzero(kept.ravel())
    H_kin = kin[kept_index, :][:, kept_index]
    return H_kin, kept

def Hamiltonian_old(s_grid, q_grids, kappa_grids, n_explicit, K_AA_grids, E_total, eta_cut):
   
    T, kept = kinetic_operator(s_grid, q_grids, kappa_grids, n_explicit, eta_cut)
    V = V_operator(K_AA_grids, q_grids, E_total, n_explicit, s_grid)
    kept_index = np.flatnonzero(kept.ravel())      
    H = (T + diags(V.ravel()[kept_index]))
    return H, kept
###############################################
def lowest_states(H, n_states, V_min, E_cut_cm):
    '''
    Method for computation of all eigenstates in the window [E0, E0 + E_cut]
    The window is divided into narrow parts, each part is computed separately
    Input:
        - H - hamiltonian
        - n_states - expected number of states in the whole window
        - V_min - minimum of potential, Hartree
        - E_cut_cm - window width, cm-1
    Output:
        - E - eigenvalues in ascending order, Hartree
        - C - eigenvectors in columns
    '''
    H = H.tocsc()

    E0 = eigsh(H, k=1, sigma=V_min - 1e-6, which="LM", return_eigenvectors=False)[0]
    print(f"E0 = {E0}")

    # about 100 states in each part
    k = 100
    n_parts = int(np.ceil(n_states / k))
    edges = np.linspace(E0 - 1e-9, E0 + E_cut_cm / HARTREE_TO_CM, n_parts + 1)

    E_list = []
    C_list = []
    for i in range(n_parts):
        sigma = (edges[i] + edges[i+1]) / 2
        half_width = (edges[i+1] - edges[i]) / 2

        # more states until the part is covered
        E, C = eigsh(H, k=k, sigma=sigma, which="LM")
        print(f"E_min = {E[0]}, E_mid = {E[len(E) % 2]} E_max = {E[-1]}")
        while np.max(np.abs(E - sigma)) < half_width:
            k = int(1.5 * k)
            E, C = eigsh(H, k=k, sigma=sigma, which="LM")

        inside = (E >= edges[i]) & (E < edges[i+1])
        E_list.append(E[inside])
        C_list.append(C[:, inside])

    E = np.concatenate(E_list)
    C = np.hstack(C_list)
    order = np.argsort(E)
    return E[order], C[:, order]

def SOLVE_STATES(grid, params):
    '''
    Method for building the hamiltonian and computation of its eigenstates
    Output:
        - H - hamiltonian
        - kept - points inside the wall
        - E, C - eigenvalues and eigenvectors
    '''
    s_grid = grid["s_grid"]
    q_grids = grid["q_grids"]
    K_AA_grid = grid["K_AA_grid"]
    E_grid = grid["E_grid"]
    n_explicit = len(params["MODES"])

    H, kept = Hamiltonian(s_grid, q_grids, grid["kappa_grid"], n_explicit, K_AA_grid, E_grid, params["ETA_CUT"])

    V = V_operator(K_AA_grid, q_grids, E_grid, n_explicit, s_grid)
    kept_index = np.flatnonzero(kept.ravel())
    V_min = V.ravel()[kept_index].min()

    E, C = lowest_states(H, params["N_STATES"], V_min, params["E_CUT_CM"])
    return H, kept, E, C


# =========================
# 6. Dynamics
# =========================
def rho_init_E_half(E, T): #my
    '''
    Method for computation of rho^(1/2) = exp(-beta (E - E0) / 2) in the energy basis
    '''
    beta = 1.0 / (kB * T)
    w_half = np.exp(-0.5 * beta * (E - E[0]))
    rho_half = np.diag(w_half).astype(np.complex128)
    return rho_half

def flux_operator(H, s_grid, kept, E, C, hbar=1.0, s0=0.0): #my
    '''
    Method for computation of flux operator F = (i/hbar) [H, P_p], P_p - projector on products (s > s0)
    Input:
        - H - hamiltonian
        - s_grid - reaction coordinate grid
        - kept - points inside the wall
        - E, C - eigenvalues and eigenvectors
        - s0 - dividing surface
    Output:
        - F_E - flux operator in the energy basis (M, M)
    '''
    a = kept.shape[0]
    P_r_grid = np.zeros(kept.shape)
    #s dimension
    for i in range(a):
        if s_grid[i] <= s0:
            P_r_grid[i] = 1.0
    kept_index = np.flatnonzero(kept.ravel())
    P_r = P_r_grid.ravel()[kept_index]
    P_p = np.ones(len(P_r))
    P_p -= P_r
    P_p_matrix = diags(P_p)
    F = (1j / hbar) * (H @ P_p_matrix - P_p_matrix @ H)
    F_E = C.T @ (F @ C)
    return F_E

def yamamoto_miller_E(E, F, T, t): #my
    '''
    Method for computation of C_ff(t) = Re Tr[rho^(1/2) F rho^(1/2) F(t)] on CPU
    Input:
        - E - eigenvalues
        - F - flux operator in the energy basis
        - T - temperature, K
        - t - time grid
    Output:
        - integral of C_ff from 0 to t
        - gamma - relative change of the integral over 20 steps
    '''
    dt = t[1] - t[0]
    hbar = 1.0

    rho = rho_init_E_half(E, T)

    phase = np.exp(-1j * E * dt / hbar)

    F = np.array(F, dtype=np.complex128)

    rho_F = rho @ F @ rho

    cff_list = []
    cff_list_int = [0.0]

    C_ff = np.einsum('ij,ji->', rho_F, F).real.item()

    cff_list.append(C_ff)
    gamma_list = [1.0]

    for i in range(1, len(t)):

        F *= phase[:, None]
        F *= phase.conj()[None, :]

        C_ff = np.einsum('ij,ji->', rho_F, F).real.item()

        C_ff_int = cff_list_int[i-1] + 0.5 * (cff_list[i-1] + C_ff) * dt

        cff_list.append(C_ff)

        cff_list_int.append(C_ff_int)

        if i > 50:
            delta20 = np.abs(cff_list_int[i-20] - cff_list_int[i])
            gamma = delta20 / cff_list_int[i]
        else:
            delta20 = 1.0
            gamma = 1.0
        print(f"time: {t[i]};    C_ff: {C_ff};    C_ff_int: {C_ff_int};    Gamma: {gamma};    Delta20: {delta20}" )
        gamma_list.append(gamma)

    return np.array(cff_list_int), np.array(gamma_list)

def fits_on_gpu(M):
    '''
    Method for checking that ~5 complex matrices (M, M) fit into free GPU memory
    '''
    if not GPU:
        return False
    free_bytes = cp.cuda.runtime.memGetInfo()[0]
    return 5 * 16.0 * M * M < 0.9 * free_bytes

def yamamoto_miller_E_gpu(E, F, T, t, E0=None):
    '''
    Method for computation of C_ff(t) = Re Tr[rho^(1/2) F rho^(1/2) F(t)] on GPU (on CPU if it does not fit)
    Input:
        - E - eigenvalues
        - F - flux operator in the energy basis
        - T - temperature, K
        - t - time grid
        - E0 - zero of energy for Boltzmann weights (E[0] if None)
    Output:
        - cff - C_ff(t)
        - cff_int - integral of C_ff from 0 to t
        - gamma - relative change of the integral over 20 steps
    '''
    if fits_on_gpu(len(E)):
        xp = cp
    else:
        xp = np
        print(f"yamamoto_miller_E_gpu: M = {len(E)} does not fit on GPU (or no cupy), running on CPU", flush=True)

    if E0 is None:
        E0 = E[0]
    dt = t[1] - t[0]
    hbar = 1.0
    beta = 1.0 / (kB * T)

    # ---------- GPU ----------
    rho_half = np.diag(np.exp(-0.5 * beta * (E - E0))).astype(np.complex128)
    rho_half = xp.asarray(rho_half)
    phase = xp.asarray(np.exp(-1j * E * dt / hbar))
    F = xp.array(F, dtype=np.complex128)
    rho_F = rho_half @ F @ rho_half

    C_ff = xp.einsum('ij,ji->', rho_F, F).real.item()
    cff_list = [C_ff]
    cff_int_list = [0.0]
    gamma_list = [1.0]

    for i in range(1, len(t)):

        # F(t + dt)_mn = e^{-iE_m dt} F(t)_mn e^{+iE_n dt}
        F *= phase[:, None]
        F *= phase.conj()[None, :]

        C_ff = xp.einsum('ij,ji->', rho_F, F).real.item()
        C_ff_int = cff_int_list[i-1] + 0.5 * (cff_list[i-1] + C_ff) * dt
        cff_list.append(C_ff)
        cff_int_list.append(C_ff_int)

        if i > 50:
            gamma = np.abs(cff_int_list[i-20] - C_ff_int) / C_ff_int
        else:
            gamma = 1.0
        gamma_list.append(gamma)

        if i % 1000 == 0:
            print(f"time: {t[i]};    C_ff: {C_ff};    C_ff_int: {C_ff_int};    Gamma: {gamma}", flush=True)

    del F, rho_F, rho_half
    if xp is cp:
        cp.get_default_memory_pool().free_all_blocks()

    return np.array(cff_list), np.array(cff_int_list), np.array(gamma_list)

def plateau_index(t, gamma, window):
    '''
    Method for finding the plateau point t_p: minimum of gamma inside the window [t1, t2]
    '''
    start = int(np.searchsorted(t, window[0]))
    cut = int(np.searchsorted(t, window[1])) + 1
    best = start
    for i in range(start, cut):
        if gamma[i] < gamma[best]:
            best = i
    return best

def positive_negative_parts(cff, t, i_end):
    '''
    Method for integration of positive and negative parts of C_ff from 0 to t_p
    Input:
        - cff - C_ff on the grid t
        - i_end - idx of t_p
    Output:
        - I_plus (>= 0), I_minus (<= 0); I_plus + I_minus = I(t_p)
    '''
    I_plus = 0.0
    I_minus = 0.0
    for i in range(1, i_end + 1):
        a = cff[i - 1]
        b = cff[i]
        h = t[i] - t[i - 1]
        if a >= 0.0 and b >= 0.0:
            I_plus += 0.5 * (a + b) * h
        elif a <= 0.0 and b <= 0.0:
            I_minus += 0.5 * (a + b) * h
        else:
            h_a = h * abs(a) / (abs(a) + abs(b))
            h_b = h - h_a
            if a > 0.0:
                I_plus += 0.5 * a * h_a
                I_minus += 0.5 * b * h_b
            else:
                I_minus += 0.5 * a * h_a
                I_plus += 0.5 * b * h_b
    return I_plus, I_minus

def complex_partition(E, C, s_grid, kept, s_first, T, s_last=0.0):
    '''
    Method for computation of partition function of the complex s_first <= s <= s_last
        Q_C = sum_m exp(-beta (E_m - E_0)) <m|P_c|m>
    '''
    rho = rho_init_E_half(E, T).real                   # ρ^½_mm² = exp(−β(E_m − E_0))
    s_of_node = s_grid[np.nonzero(kept)[0]]
    P_c = np.zeros(len(s_of_node))
    for n in range(len(s_of_node)):
        if s_first <= s_of_node[n] <= s_last:
            P_c[n] = 1.0
    Q_C = 0.0
    for m in range(len(E)):
        Q_C += rho[m, m] ** 2 * np.sum(P_c * C[:, m] ** 2)
    return Q_C

def Q_C_at_T(E_low, weight_C, T):
    '''
    Method for computation of Q_C(T) from saved levels (without diagonalization)
    Input:
        - E_low - lowest levels, Hartree
        - weight_C - weights of states on the complex
        - T - temperature, K
    '''
    beta = 1.0 / (kB * T)
    Q_C = 0.0
    for m in range(len(E_low)):
        Q_C += np.exp(-beta * (E_low[m] - E_low[0])) * weight_C[m]
    return Q_C

def DYNAMICS(grid, params):
    '''
    Method for computation of the rate constant for one isotopologue
    Input:
        - grid - dictionary from PES_GRID
        - params - model parameters
    Output:
        - result - dictionary: C_ff, I(t), t_p, I(t_p), Q_C, Q_r, eps, k, ...
    '''
    s_grid = grid["s_grid"]
    T = params["T"]

    H, kept, E, C = SOLVE_STATES(grid, params)
    F = flux_operator(H, s_grid, kept, E, C)

    t = np.arange(0.0, params["T_MAX"], params["DT"])
    cff, cff_int, gamma = yamamoto_miller_E_gpu(E, F, T, t)
    i_p = plateau_index(t, gamma, params["T_P_WINDOW"])
    I_plus, I_minus = positive_negative_parts(cff, t, i_p)

    I_tp = cff_int[i_p]
    Q_C = complex_partition(E, C, s_grid, kept, grid["s_first"], T)
    Q_r = complex_partition(E, C, s_grid, kept, s_grid[0], T)

    eps = grid["zpe_bath_first"] + (E[0] - grid["E_grid"][0])

    # weights of states on the complex, for Q_C at other temperatures (Q_C_at_T)
    s_of_node = s_grid[np.nonzero(kept)[0]]
    in_complex = (s_of_node >= grid["s_first"]) & (s_of_node <= 0.0)
    weight_C = np.sum(C[in_complex, :]**2, axis=0)

    result = {}
    result["E"] = E
    result["F_E"] = F
    result["weight_C"] = weight_C
    result["t"] = t
    result["C_ff"] = cff
    result["I"] = cff_int
    result["gamma"] = gamma
    result["i_p"] = i_p
    result["t_p"] = t[i_p]
    result["I_tp"] = I_tp
    result["I_plus"] = I_plus
    result["I_minus"] = I_minus
    result["ratio_plateau"] = I_tp / I_plus           # ξ = (I₊ + I₋) / I₊
    result["Q_C"] = Q_C
    result["Q_r"] = Q_r
    result["eps"] = eps
    result["k"] = I_tp / Q_C
    result["M"] = len(E)
    return result

def MAIN(variant, T, folder=".", isotopologues=ISOTOPOLOGUES):
    '''
    Method for computation of dynamics for all isotopologues at temperature T
    Input:
        - variant - set of explicit modes
        - T - temperature, K
        - folder - existing folder for .npz (current folder by default)
        - isotopologues - list of isotopologues, for example ["PhCH2OH"] (all by default)
    Output:
        - results - list of dictionaries from DYNAMICS in the order of isotopologues
    '''
    DATA = np.load("data.npz")
    results = []
    for isotopologue in isotopologues:
        params = PARAMETERS(variant, isotopologue)
        params["T"] = T
        grid = GRID_FOR_ISOTOPOLOGUE(DATA, params)
        r = DYNAMICS(grid, params)
        results.append(r)
        np.savez(os.path.join(folder, f"cff_{variant}_{isotopologue}_T{T:.0f}.npz"), T=T, **r)
    return results


# =========================
# 7. Analysis of saved results
# =========================
def ANALYSIS_CFF(files, params):
    '''
    Method for computation of C_ff from saved eigenvalues and flux operators
    Input:
        - files - list of .npz with E and F_E
        - params - dictionary with T, DT, T_MAX, T_P_WINDOW
    Output:
        - results - list of dictionaries, one for each file
    '''
    t = np.arange(0.0, params["T_MAX"], params["DT"])
    results = []
    print(f"{'file':<60} {'M':>5} {'t_p':>8} {'I(t_p)':>12} {'I+':>12} {'I-':>12} {'I(t_p)/I+':>10} {'|I-|/I+':>10}")

    for path in files:
        d = np.load(path)
        E = d["E"]
        if "E_low" in d.files:
            E0 = d["E_low"][0]
        else:
            E0 = E[0]

        cff, cff_int, gamma = yamamoto_miller_E_gpu(E, d["F_E"], params["T"], t, E0)
        i_p = plateau_index(t, gamma, params["T_P_WINDOW"])
        I_plus, I_minus = positive_negative_parts(cff, t, i_p)
        t_p = t[i_p]
        I_tp = cff_int[i_p]
        ratio_plateau = I_tp / I_plus
        ratio_minus = abs(I_minus) / I_plus

        r = {}
        r["file"] = path
        r["M"] = len(E)
        r["t"] = t
        r["C_ff"] = cff
        r["I"] = cff_int
        r["gamma"] = gamma
        r["i_p"] = i_p
        r["t_p"] = t_p
        r["I_tp"] = I_tp
        r["I_plus"] = I_plus
        r["I_minus"] = I_minus
        r["ratio_plateau"] = ratio_plateau
        r["ratio_minus"] = ratio_minus
        results.append(r)

        print(
            f"{os.path.basename(path):<60} {len(E):5d} {t_p:8.0f} "
            f"{I_tp:12.5e} {I_plus:12.5e} {I_minus:12.5e} "
            f"{ratio_plateau:10.5f} {ratio_minus:10.5f}",
            flush=True
        )
    return results

def load_cff(folder, variant, iso, T):
    '''
    Method for reading saved C_ff of one isotopologue at temperature T
    '''
    return np.load(os.path.join(folder, f"T{T:.0f}", f"cff_{variant}_{iso}_T{T:.0f}.npz"))


def isotope_effects(res, T):
    '''
    Method for computation of isotope effects
    Input:
        - res - list of results in the order of ISOTOPOLOGUES
        - T - temperature, K
    Output:
        - kH_kD - k(PhCH2OH) / k(PhCD2OH)
        - pie - product isotope effect
    '''
    beta = 1.0 / (kB * T)
    HH, DD, Htr, Dtr = res
    kH_kD = HH["k"] / DD["k"]
    rate_H = Htr["I_tp"] * np.exp(-beta * Htr["eps"])
    rate_D = Dtr["I_tp"] * np.exp(-beta * Dtr["eps"])
    pie = rate_H / rate_D
    return kH_kD, pie

def K_OF_T(folder, variant, temperatures):
    '''
    Method for computation of k(T) from saved files
        HH, DD: k = I(t_p) / Q_C
        Htr, Dtr - one molecule: common zero of energy and common Q_C, so k_Htr / k_Dtr = PIE
    Output:
        - k - {isotopologue: array k(T)}
        - ratio - {isotopologue: array (I+ + I-) / I+}
    '''
    k = {}
    ratio = {}
    for iso in ISOTOPOLOGUES:
        k[iso] = []
        ratio[iso] = []

    for T in temperatures:
        beta = 1.0 / (kB * T)
        I_tp = {}
        Q_C = {}
        eps = {}
        for iso in ISOTOPOLOGUES:
            d = load_cff(folder, variant, iso, T)
            I_tp[iso] = float(d["I_tp"])
            Q_C[iso] = float(d["Q_C"])
            eps[iso] = float(d["eps"])
            ratio[iso].append(float(d["ratio_plateau"]))

        for iso in ["PhCH2OH", "PhCD2OH"]:
            k[iso].append(I_tp[iso] / Q_C[iso])

        eps0 = min(eps["PhCHDOH_Htr"], eps["PhCDHOH_Dtr"])
        w_H = np.exp(-beta * (eps["PhCHDOH_Htr"] - eps0))
        w_D = np.exp(-beta * (eps["PhCDHOH_Dtr"] - eps0))
        Q_sum = Q_C["PhCHDOH_Htr"] * w_H + Q_C["PhCDHOH_Dtr"] * w_D
        k["PhCHDOH_Htr"].append(I_tp["PhCHDOH_Htr"] * w_H / Q_sum)
        k["PhCDHOH_Dtr"].append(I_tp["PhCDHOH_Dtr"] * w_D / Q_sum)

    for iso in ISOTOPOLOGUES:
        k[iso] = np.array(k[iso])
        ratio[iso] = np.array(ratio[iso])
    return k, ratio

def arrhenius_fit(temperatures, k):
    '''
    Method for computation of activation energy: ln k = ln A - Ea / (R T)
    Output:
        - Ea - activation energy, kcal/mol
        - ln_A - logarithm of pre-exponential factor
    '''
    R = 1.987204e-3                                       # kcal/(mol K)
    slope, ln_A = np.polyfit(1.0 / np.array(temperatures), np.log(k), 1)
    return -slope * R, ln_A


# =========================
# 8. Tables
# =========================
def save_lines(lines, path):
    '''
    Method for writing table lines to the file
    '''
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")

def TABLE_AT_T(variant, T, res, K_ratio_298):
    '''
    Method for building the table at one temperature
    Output:
        - lines - table lines
        - kH_kD, pie - isotope effects
    '''
    kH_kD, pie = isotope_effects(res, T)

    lines = []
    lines.append(f"variant = {variant}, zpe, κ; T = {T:.0f} K")
    lines.append(
        f"{'isotopologue':<12} {'M':>5} {'t_p':>8} {'I(t_p)':>12} {'Q_C':>9} {'ε, a.u.':>12} "
        f"{'k=I/Q_C':>12} {'I+':>12} {'I-':>12} {'ξ':>8}"
    )
    for i in range(len(ISOTOPOLOGUES)):
        r = res[i]
        lines.append(
            f"{ISOTOPOLOGUES[i]:<12} {r['M']:5d} {r['t_p']:8.0f} {r['I_tp']:12.5e} {r['Q_C']:9.5f} {r['eps']:12.7f} "
            f"{r['k']:12.5e} {r['I_plus']:12.5e} {r['I_minus']:12.5e} {r['ratio_plateau']:8.5f}"
        )

    line = f"kH/kD = {kH_kD:.4f}; PIE = {pie:.4f}"
    if abs(T - 298.0) < 1.0:
        line += f"; KIE = {K_ratio_298 * kH_kD:.3f} (K_H/K_D = {K_ratio_298:.3f})"
    lines.append(line)
    return lines, kH_kD, pie

def WRITE_K_OF_T(temperatures, k, ratio, path):
    '''
    Method for writing k(T), isotope effects and Arrhenius parameters
    '''
    HH, DD, Htr, Dtr = ISOTOPOLOGUES

    lines = []
    lines.append("k(T): HH, DD — I(t_p)/Q_C; Htr, Dtr — common zero ε0 and Q_C(Htr) + Q_C(Dtr) (see K_OF_T)")
    lines.append(
        f"{'T, K':>6} {'k HH':>12} {'k DD':>12} {'k Htr':>12} {'k Dtr':>12} {'kH/kD':>8} {'PIE':>8}  "
        f"(I++I-)/I+: HH DD Htr Dtr"
    )
    for j in range(len(temperatures)):
        kH_kD = k[HH][j] / k[DD][j]
        pie = k[Htr][j] / k[Dtr][j]
        lines.append(
            f"{temperatures[j]:6.0f} {k[HH][j]:12.4e} {k[DD][j]:12.4e} {k[Htr][j]:12.4e} {k[Dtr][j]:12.4e} "
            f"{kH_kD:8.4f} {pie:8.4f}  "
            f"{ratio[HH][j]:.3f} {ratio[DD][j]:.3f} {ratio[Htr][j]:.3f} {ratio[Dtr][j]:.3f}"
        )

    lines.append("")
    lines.append("Arrhenius ln k = ln A − Ea/(RT):")
    Ea = {}
    ln_A = {}
    for iso in ISOTOPOLOGUES:
        Ea[iso], ln_A[iso] = arrhenius_fit(temperatures, k[iso])
        lines.append(f"  {iso:<12} Ea = {Ea[iso]:.2f} kcal/mol ({Ea[iso] * 4.184:.2f} kJ/mol), ln A = {ln_A[iso]:.3f}")

    dEa = Ea[DD] - Ea[HH]
    A_ratio = np.exp(ln_A[HH] - ln_A[DD])
    lines.append(f"  Ea(DD) − Ea(HH) = {dEa:.2f} kcal/mol, A_HH/A_DD = {A_ratio:.3f}")

    dEa = Ea[Dtr] - Ea[Htr]
    A_ratio = np.exp(ln_A[Htr] - ln_A[Dtr])
    lines.append(f"  Ea(Dtr) − Ea(Htr) = {dEa:.2f} kcal/mol, A_Htr/A_Dtr = {A_ratio:.3f}")

    save_lines(lines, path)
    print("\n".join(lines), flush=True)


# =========================
# 9. Plots
# =========================
def legend_title(T):
    if T is None:
        return None
    return f"T = {T:.0f} K"

def k_label(k):
    '''
    Method for writing k as 7.71*10^-10 for the legend
    '''
    exponent = int(np.floor(np.log10(k)))
    return r"%.2f$\cdot10^{%d}$" % (k / 10.0 ** exponent, exponent)

def PLOT_CFF(results, labels, path, t_short=3000.0, T=None):
    '''
    Method for plotting C_ff(t) up to t_short and its integral I(t) with the plateau point
    Input:
        - results - list of dictionaries with t, C_ff, I, t_p, I_tp
        - labels - names of curves
        - path - name of .png
        - T - temperature for the legend
    '''
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.6))

    for i in range(len(results)):
        r = results[i]
        t = r["t"]
        short = t <= t_short
        color = f"C{i}"
        axes[0].plot(t[short], r["C_ff"][short] * 1e12, color=color, label=labels[i])
        axes[1].plot(t, r["I"] * 1e9, color=color, label=labels[i])
        axes[1].plot(r["t_p"], r["I_tp"] * 1e9, "o", color=color)

    axes[0].axhline(0.0, color="black", lw=0.6)
    axes[0].set_xlabel("t, a.u.")
    axes[0].set_ylabel(r"$C_{ff}(t)$, $10^{-12}$ a.u.$^{-2}$")
    axes[0].set_title("а)", loc="left")
    axes[0].legend(title=legend_title(T))

    axes[1].plot([], [], "o", color="gray", label="$t_p$ (плато)")
    axes[1].set_xlabel("t, a.u.")
    axes[1].set_ylabel(r"$I(t)$, $10^{-9}$ a.u.$^{-1}$")
    axes[1].set_title("б)", loc="left")
    axes[1].legend(title=legend_title(T))

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

def PLOT_CFF_NORM(results, labels, path, T=None):
    '''
    Method for plotting I(t) / max I(t) with the plateau point
    '''
    fig, ax = plt.subplots(figsize=(7.5, 3.8))

    for i in range(len(results)):
        r = results[i]
        I_max = np.max(r["I"])
        color = f"C{i}"
        ax.plot(r["t"], r["I"] / I_max, color=color, label=labels[i])
        ax.plot(r["t_p"], r["I_tp"] / I_max, "o", color=color)

    ax.axhline(0.0, color="black", lw=0.6)
    ax.plot([], [], "o", color="gray", label="$t_p$ (плато)")
    ax.set_xlabel("t, a.u.")
    ax.set_ylabel(r"$I(t)\,/\,\max_t I(t)$")
    ax.legend(title=legend_title(T))

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

def PLOT_CFF_NORM_T(folder, variant, temperatures, k, path, t_max=None):
    '''
    Method for plotting I(t) / max I(t) at all temperatures, one panel for each isotopologue
    Input:
        - folder - folder with T<T>/
        - k - dictionary from K_OF_T
        - path - name of .png
        - t_max - plot only t <= t_max (None - all)
    '''
    panels = ["а)", "б)", "в)", "г)"]
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.0), sharex=True, sharey=True)

    for i in range(len(ISOTOPOLOGUES)):
        iso = ISOTOPOLOGUES[i]
        ax = axes[i // 2][i % 2]

        for j in range(len(temperatures)):
            T = temperatures[j]
            d = load_cff(folder, variant, iso, T)
            t = d["t"]
            t_p = float(d["t_p"])
            I_max = np.max(d["I"])
            I_norm = d["I"] / I_max
            color = f"C{j}"
            label = f"T = {T:.0f} K, k = {k_label(k[iso][j])} a.u."

            if t_max is None:
                shown = t <= t[-1]
            else:
                shown = t <= t_max
            ax.plot(t[shown], I_norm[shown], color=color, label=label)
            if t_max is None or t_p <= t_max:
                ax.plot(t_p, float(d["I_tp"]) / I_max, "o", color=color)

        ax.axhline(0.0, color="black", lw=0.6)
        ax.set_title(panels[i] + " " + iso, loc="left")
        ax.legend(fontsize=8)
        if i >= 2:
            ax.set_xlabel("t, a.u.")
        if i % 2 == 0:
            ax.set_ylabel(r"$I(t)\,/\,\max_t I(t)$")

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

def PLOT_RECROSSING_T(folder, variant, temperatures, k, path, t_after=8000.0):
    '''
    Method for plotting recrossing: I(t) / max I(t), time is counted from the maximum of I
    Input:
        - t_after - plot up to this time after the maximum
        - the rest - as in PLOT_CFF_NORM_T
    '''
    panels = ["а)", "б)", "в)", "г)"]
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.0), sharex=True, sharey=True)

    for i in range(len(ISOTOPOLOGUES)):
        iso = ISOTOPOLOGUES[i]
        ax = axes[i // 2][i % 2]

        for j in range(len(temperatures)):
            T = temperatures[j]
            d = load_cff(folder, variant, iso, T)
            i_max = int(np.argmax(d["I"]))
            I_max = d["I"][i_max]
            I_norm = d["I"] / I_max
            t_shift = d["t"] - d["t"][i_max]
            shown = t_shift <= t_after
            plateau = float(d["I_tp"]) / I_max
            label = f"T = {T:.0f} K, k = {k_label(k[iso][j])} a.u., $I(t_p)/I_{{max}}$ = {plateau:.3f}"
            ax.plot(t_shift[shown], I_norm[shown], label=label)

        ax.axvline(0.0, color="gray", lw=0.6, ls="--")
        ax.set_title(panels[i] + " " + iso, loc="left")
        ax.legend(fontsize=7.5, loc="lower right")
        if i >= 2:
            ax.set_xlabel(r"$t - t_{max}$, a.u.")
        if i % 2 == 0:
            ax.set_ylabel(r"$I(t)\,/\,\max_t I(t)$")

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

def PLOT_PLATEAU_T(folder, variant, temperatures, path):
    '''
    Method for plotting I(t_p) / max I(t) as a function of T: a) HH and Htr, b) DD and Dtr
    '''
    groups = [["PhCH2OH", "PhCHDOH_Htr"], ["PhCD2OH", "PhCDHOH_Dtr"]]
    markers = ["o-", "s-"]
    panels = ["а)", "б)"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))

    for g in range(2):
        ax = axes[g]
        for n in range(2):
            iso = groups[g][n]
            plateau = []
            for T in temperatures:
                d = load_cff(folder, variant, iso, T)
                plateau.append(float(d["I_tp"]) / np.max(d["I"]))
            color = f"C{ISOTOPOLOGUES.index(iso)}"
            ax.plot(temperatures, plateau, markers[n], color=color, label=iso)
        ax.set_xlabel("T, K")
        ax.set_title(panels[g], loc="left")
        ax.legend()
    axes[0].set_ylabel(r"$I(t_p)\,/\,\max_t I(t)$")

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

def PLOT_ARRHENIUS(temperatures, k, labels, path):
    '''
    Method for plotting a) ln k = f(1000 / T) with Arrhenius lines, b) isotope effects = f(T)
    '''
    T = np.array(temperatures)
    x = 1000.0 / T
    x_fit = np.linspace(x.min(), x.max(), 50)
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.6))

    for i in range(len(ISOTOPOLOGUES)):
        iso = ISOTOPOLOGUES[i]
        Ea, ln_A = arrhenius_fit(T, k[iso])
        y_fit = ln_A - Ea / R_KCAL * x_fit / 1000.0
        color = f"C{i}"
        axes[0].plot(x, np.log(k[iso]), "o", color=color, label=f"{labels[i]}, $E_a$ = {Ea:.2f} ккал/моль")
        axes[0].plot(x_fit, y_fit, color=color, lw=1.0)
    axes[0].set_xlabel("1000 / T, K$^{-1}$")
    axes[0].set_ylabel(r"$\ln k$ ($k$ в a.u.)")
    axes[0].set_title("а)", loc="left")
    axes[0].legend()

    kH_kD = k["PhCH2OH"] / k["PhCD2OH"]
    pie = k["PhCHDOH_Htr"] / k["PhCDHOH_Dtr"]
    axes[1].plot(T, kH_kD, "o-", label="$k_H/k_D$")
    axes[1].plot(T, pie, "s-", label="ПІЕ")
    axes[1].set_xlabel("T, K")
    axes[1].set_ylabel("ізотопний ефект")
    axes[1].set_title("б)", loc="left")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# =========================
# 10. Overlap of TS modes
# =========================
def plot_overlap_maps(S_mw, S_cart, name_row, name_col, path):
    '''
    Method for plotting cos^2 between TS modes of two isotopologues
    Input:
        - S_mw - overlap of mass-weighted vectors
        - S_cart - overlap of cartesian displacements
        - name_row, name_col - names of isotopologues
        - path - name of .png
    '''
    n = S_cart.shape[0]
    ticks = [1, 5, 10, 15, 20, 25, 30, 35, 40, n]
    maps = [S_mw, S_cart]
    titles = ["мас-зважені вектори e", "декартові зміщення X = e/√m, нормовані"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), constrained_layout=True)

    for i in range(2):
        ax = axes[i]
        im = ax.imshow(maps[i] ** 2, cmap="Blues", vmin=0, vmax=1, origin="lower",
                       extent=[0.5, n + 0.5, 0.5, n + 0.5], interpolation="nearest")
        ax.set_title(titles[i], fontsize=11)
        ax.set_xlabel(f"мода {name_col} (номер у ПС)")
        ax.set_ylabel(f"мода {name_row} (номер у ПС)")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        frame = plt.Rectangle((10.5, 10.5), 2, 2, fill=False, edgecolor="#333333", lw=1.0)
        ax.add_patch(frame)

    fig.colorbar(im, ax=axes, shrink=0.85, label="cos²")
    fig.suptitle(f"Перекривання мод ПС: {name_row} × {name_col} (рамка — моди 11–12)", fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)

def OVERLAP_ANALYSIS():
    '''
    Method for comparison of TS modes of isotopologues (choice of explicit modes 11 + 12)
    '''
    DATA = np.load("data.npz")
    H, coords, energies, masses_nat, grads, ts_idx = READ_DATA(DATA)
    e_mw_list = []
    e_cart_list = []

    for isotopologue in ISOTOPOLOGUES:
        params = PARAMETERS("585_556", isotopologue)
        masses = isotopologue_masses(masses_nat, params)
        coords_mw_list, grads_mw_list, H_mw_list = PREPARE_DATA(coords, H, grads, masses, ts_idx)
        tangents = path_tangents(coords_mw_list, grads_mw_list, H_mw_list, masses, ts_idx, masses_nat)
        nu_ts, e_list, K_list = force_const_aligned(H_mw_list, tangents, ts_idx, coords_mw_list, masses)

        e_mw = e_list[ts_idx]
        e_cart = e_mw / np.sqrt(np.repeat(masses, 3))[:, None]
        e_cart = e_cart / np.linalg.norm(e_cart, axis=0)
        e_mw_list.append(e_mw)
        e_cart_list.append(e_cart)

    pairs = [(0, 1), (0, 2), (0, 3), (2, 3)]
    for i, j in pairs:
        name_i = ISOTOPOLOGUES[i]
        name_j = ISOTOPOLOGUES[j]
        S_mw = e_mw_list[i].T @ e_mw_list[j]
        S_cart = e_cart_list[i].T @ e_cart_list[j]
        print(f"{name_i} x {name_j}, cos² of modes 11-12 (cartesian):")
        print(S_cart[10:12, 10:12] ** 2)
        plot_overlap_maps(S_mw, S_cart, name_i, name_j, f"overlap_{name_i}_{name_j}.png")


# =========================
# 11. Calculations
# =========================
def VARIATE(variant, T, folder, s0_half_width=100.0):
    '''
    Method for scanning the dividing surface s0 with the step of s grid, all isotopologues
    Input:
        - variant - set of explicit modes
        - T - temperature, K
        - folder - folder for results
        - s0_half_width - scan from -s0_half_width to +s0_half_width, au
    Output:
        - results - {isotopologue: dictionary with arrays over s0}
    '''
    DATA = np.load("data.npz")
    os.makedirs(folder, exist_ok=True)

    lines = []
    lines.append(f"variant = {variant}; T = {T:.0f} K; scan of dividing surface s0 (a.u.); ξ = (I₊ + I₋)/I₊")
    lines.append(
        f"{'isotopologue':<12} {'s0':>8} {'t_p':>8} {'I(t_p)':>12} {'I+':>12} {'I-':>12} {'ξ':>8} "
        f"{'Q_C':>9} {'Q_C(s0)':>9} {'k=I/Q_C':>12}"
    )

    results = {}
    for isotopologue in ISOTOPOLOGUES:
        params = PARAMETERS(variant, isotopologue)
        params["T"] = T
        grid = GRID_FOR_ISOTOPOLOGUE(DATA, params)
        s_grid = grid["s_grid"]
        s_first = grid["s_first"]

        H, kept, E, C = SOLVE_STATES(grid, params)
        t = np.arange(0.0, params["T_MAX"], params["DT"])
        Q_C = complex_partition(E, C, s_grid, kept, s_first, T)

        s0_list = []
        t_p_list = []
        I_tp_list = []
        I_plus_list = []
        I_minus_list = []
        xi_list = []
        cff_list = []
        Q_C_s0_list = []

        for s0 in s_grid:
            if abs(s0) > s0_half_width:
                continue

            F = flux_operator(H, s_grid, kept, E, C, s0=s0)
            cff, cff_int, gamma = yamamoto_miller_E_gpu(E, F, T, t)
            i_p = plateau_index(t, gamma, params["T_P_WINDOW"])
            I_plus, I_minus = positive_negative_parts(cff, t, i_p)
            t_p = t[i_p]
            I_tp = cff_int[i_p]
            xi = (I_plus + I_minus) / I_plus
            Q_C_s0 = complex_partition(E, C, s_grid, kept, s_first, T, s_last=s0)

            s0_list.append(s0)
            t_p_list.append(t_p)
            I_tp_list.append(I_tp)
            I_plus_list.append(I_plus)
            I_minus_list.append(I_minus)
            xi_list.append(xi)
            cff_list.append(cff)
            Q_C_s0_list.append(Q_C_s0)

            line = (
                f"{isotopologue:<12} {s0:8.2f} {t_p:8.0f} {I_tp:12.5e} {I_plus:12.5e} {I_minus:12.5e} {xi:8.5f} "
                f"{Q_C:9.5f} {Q_C_s0:9.5f} {I_tp / Q_C:12.5e}"
            )
            lines.append(line)
            print(line, flush=True)

        r = {}
        r["s0"] = np.array(s0_list)
        r["t"] = t
        r["C_ff"] = np.array(cff_list)
        r["t_p"] = np.array(t_p_list)
        r["I_tp"] = np.array(I_tp_list)
        r["I_plus"] = np.array(I_plus_list)
        r["I_minus"] = np.array(I_minus_list)
        r["xi"] = np.array(xi_list)
        r["Q_C"] = Q_C
        r["Q_C_s0"] = np.array(Q_C_s0_list)
        results[isotopologue] = r

        np.savez(os.path.join(folder, f"s0scan_{variant}_{isotopologue}_T{T:.0f}.npz"), M=len(E), T=T, **r)
        save_lines(lines, os.path.join(folder, f"s0scan_{variant}_T{T:.0f}.out"))
    return results

def SCAN_T(variant, temperatures, folder):
    '''
    Method for computation of full dynamics at each temperature: tables, .npz and plots
    Input:
        - variant - set of explicit modes
        - temperatures - list of temperatures, K
        - folder - folder for results, each T is saved to T<T>/
    '''
    os.makedirs(folder, exist_ok=True)

    table = []
    table.append(f"variant = {variant}, zpe, κ — temperature dependence (ξ = (I₊ + I₋)/I₊)")
    table.append(
        f"{'T, K':>6} {'k HH':>12} {'k DD':>12} {'k Htr':>12} {'k Dtr':>12} {'kH/kD':>8} {'PIE':>8} "
        f"{'ξ HH':>7} {'ξ DD':>7} {'ξ Htr':>7} {'ξ Dtr':>7}"
    )

    for T in temperatures:
        out_dir = os.path.join(folder, f"T{T:.0f}")
        os.makedirs(out_dir, exist_ok=True)

        res = MAIN(variant, T, out_dir)
        lines, kH_kD, pie = TABLE_AT_T(variant, T, res, K_RATIO_298)
        save_lines(lines, os.path.join(out_dir, f"cff_{variant}_T{T:.0f}.out"))
        print("\n".join(lines) + "\n", flush=True)

        PLOT_CFF(res, ISOTOPOLOGUES, os.path.join(out_dir, f"cff_{variant}_T{T:.0f}.png"), T=T)
        PLOT_CFF_NORM(res, ISOTOPOLOGUES, os.path.join(out_dir, f"cff_int_norm_{variant}_T{T:.0f}.png"), T=T)

        HH, DD, Htr, Dtr = res
        table.append(
            f"{T:6.0f} {HH['k']:12.4e} {DD['k']:12.4e} {Htr['k']:12.4e} {Dtr['k']:12.4e} {kH_kD:8.4f} {pie:8.4f} "
            f"{HH['ratio_plateau']:7.4f} {DD['ratio_plateau']:7.4f} {Htr['ratio_plateau']:7.4f} {Dtr['ratio_plateau']:7.4f}"
        )

    save_lines(table, os.path.join(folder, f"cff_{variant}_T.out"))
    print("\n".join(table), flush=True)

def SAVED_T(variant, temperatures, folder):
    '''
    Method for computation of C_ff at each temperature from saved E and F_E (without diagonalization)
    Input:
        - variant - set of explicit modes
        - temperatures - list of temperatures, K
        - folder - folder with code_<variant>_zpe_kappa_contr_<isotopologue>.npz, results are saved here too
    '''
    table = []
    table.append(f"variant = {variant}, zpe, κ — temperature dependence")
    table.append(
        f"{'T, K':>6} {'k HH':>12} {'k DD':>12} {'k Htr':>12} {'k Dtr':>12} {'kH/kD':>8} {'PIE':>8}  "
        f"(I++I-)/I+: HH DD Htr Dtr"
    )

    for T in temperatures:
        out_dir = os.path.join(folder, f"T{T:.0f}")
        os.makedirs(out_dir, exist_ok=True)

        res = []
        for iso in ISOTOPOLOGUES:
            params = PARAMETERS(variant, iso)
            params["T"] = T
            path = os.path.join(folder, f"code_{variant}_zpe_kappa_contr_{iso}.npz")
            d = np.load(path)

            r = ANALYSIS_CFF([path], params)[0]
            r["Q_C"] = Q_C_at_T(d["E_low"], d["weight_C"], T)
            r["k"] = r["I_tp"] / r["Q_C"]
            r["eps"] = float(d["eps"])
            res.append(r)

            np.savez(
                os.path.join(out_dir, f"cff_{variant}_{iso}_T{T:.0f}.npz"),
                t=r["t"],
                C_ff=r["C_ff"],
                I=r["I"],
                gamma=r["gamma"],
                i_p=r["i_p"],
                t_p=r["t_p"],
                I_tp=r["I_tp"],
                I_plus=r["I_plus"],
                I_minus=r["I_minus"],
                ratio_plateau=r["ratio_plateau"],
                ratio_minus=r["ratio_minus"],
                Q_C=r["Q_C"],
                k=r["k"],
                eps=r["eps"],
                T=T,
                source=path
            )

        kH_kD, pie = isotope_effects(res, T)
        lines = []
        lines.append(f"variant = {variant}, zpe, κ; T = {T:.0f} K")
        lines.append(
            f"{'isotopologue':<12} {'t_p':>8} {'I(t_p)':>12} {'Q_C':>9} {'k=I/Q_C':>12} "
            f"{'I+':>12} {'I-':>12} {'(I++I-)/I+':>10}"
        )
        for i in range(len(ISOTOPOLOGUES)):
            r = res[i]
            lines.append(
                f"{ISOTOPOLOGUES[i]:<12} {r['t_p']:8.0f} {r['I_tp']:12.5e} {r['Q_C']:9.5f} {r['k']:12.5e} "
                f"{r['I_plus']:12.5e} {r['I_minus']:12.5e} {r['ratio_plateau']:10.5f}"
            )
        lines.append(
            f"kH/kD = {kH_kD:.4f}; PIE = {pie:.4f}; "
            f"KIE = kH/kD · K_H/K_D (K_H/K_D = {K_RATIO_298:.3f} only at 298 K: {K_RATIO_298 * kH_kD:.3f})"
        )
        save_lines(lines, os.path.join(out_dir, f"cff_{variant}_T{T:.0f}.out"))
        print("\n".join(lines), flush=True)

        PLOT_CFF(res, ISOTOPOLOGUES, os.path.join(out_dir, f"cff_{variant}_T{T:.0f}.png"), T=T)
        PLOT_CFF_NORM(res, ISOTOPOLOGUES, os.path.join(out_dir, f"cff_int_norm_{variant}_T{T:.0f}.png"), T=T)

        HH, DD, Htr, Dtr = res
        table.append(
            f"{T:6.0f} {HH['k']:12.4e} {DD['k']:12.4e} {Htr['k']:12.4e} {Dtr['k']:12.4e} {kH_kD:8.4f} {pie:8.4f}  "
            f"{HH['ratio_plateau']:.3f} {DD['ratio_plateau']:.3f} {Htr['ratio_plateau']:.3f} {Dtr['ratio_plateau']:.3f}"
        )

    save_lines(table, os.path.join(folder, f"cff_{variant}_T.out"))
    print("\n".join(table), flush=True)

    k, ratio = K_OF_T(folder, variant, temperatures)
    WRITE_K_OF_T(temperatures, k, ratio, os.path.join(folder, f"k_T_{variant}.out"))
    PLOT_ARRHENIUS(temperatures, k, ISOTOPOLOGUES, os.path.join(folder, f"arrhenius_{variant}.png"))
    PLOT_CFF_NORM_T(folder, variant, temperatures, k, os.path.join(folder, f"cff_int_norm_{variant}_T.png"))
    PLOT_CFF_NORM_T(folder, variant, temperatures, k, os.path.join(folder, f"cff_int_norm_{variant}_T_3000.png"), t_max=3000.0)
    PLOT_RECROSSING_T(folder, variant, temperatures, k, os.path.join(folder, f"recrossing_{variant}_T.png"))
    PLOT_PLATEAU_T(folder, variant, temperatures, os.path.join(folder, f"plateau_{variant}_T.png"))

def load_run_nozpe():
    '''
    Method for loading run_nozpe.py (contracted basis)
    '''
    spec = importlib.util.spec_from_file_location("run_nozpe", "run_nozpe.py")
    rn = importlib.util.module_from_spec(spec)
    sys.modules["run_nozpe"] = rn
    spec.loader.exec_module(rn)
    return rn

def MAIN_CONTRACTED(variant, out_dir):
    '''
    Method for computation of dynamics in the contracted basis, all isotopologues at 298 K
    (requires run_nozpe.py in the current folder)
    Input:
        - variant - set of explicit modes
        - out_dir - folder for results
    '''
    rn = load_run_nozpe()
    os.makedirs(out_dir, exist_ok=True)
    DATA = np.load("data.npz")
    out = open(os.path.join(out_dir, f"cff_{variant}_contr.out"), "w")

    header = (
        f"variant = {variant}, zpe, kappa; contracted basis S_FULL = {rn.S_FULL:.0f}, N_T = {rn.N_T:d}\n"
        f"{'isotopologue':<12} {'M':>5} {'N':>7} {'N_c':>7} {'t_p':>8} {'I(t_p)':>12} {'Q_C':>9} {'Q_r':>9} "
        f"{'ε, a.u.':>12} {'k=I/Q_C':>11}"
    )
    print(header, flush=True)
    out.write(header + "\n")

    results = []
    lines = []
    for isotopologue in ISOTOPOLOGUES:
        params = PARAMETERS(variant, isotopologue)
        grid = GRID_FOR_ISOTOPOLOGUE(DATA, params)
        r = rn.dynamics_contracted(grid, params)
        r["k"] = r["I_tp"] / r["Q_C"]
        results.append(r)

        np.savez(
            os.path.join(out_dir, f"cff_{variant}_contr_{isotopologue}.npz"),
            t=r["t"],
            C_ff=r["cff"],
            I=r["cff_int"],
            gamma=r["gamma"],
            i_p=r["i_p"],
            I_tp=r["I_tp"],
            t_p=r["t_p"],
            Q_C=r["Q_C"],
            Q_r=r["Q_r"],
            eps=r["eps"],
            M=r["M"],
            F_E=r["F_E"],
            E=r["E"],
            C=r["C"],
            slice_of_function=r["slice_of_function"],
            s_grid=grid["s_grid"],
            E_low=r["E_low"],
            weight_C=r["weight_C"],
            weight_r=r["weight_r"],
            T=params["T"]
        )

        line = (
            f"{isotopologue:<12} {r['M']:5d} {r['N']:7d} {r['N_c']:7d} {r['t_p']:8.0f} {r['I_tp']:12.4e} "
            f"{r['Q_C']:9.5f} {r['Q_r']:9.5f} {r['eps']:12.7f} {r['k']:11.4e}"
        )
        lines.append(line)
        print(line, flush=True)
        out.write(line + "\n")
        out.flush()

    print("\nall isotopologues:", flush=True)
    print("\n".join(lines), flush=True)

    kH_kD, pie = isotope_effects(results, 298.0)
    line = f"k_H/k_D = {kH_kD:.4f}, KIE = {K_RATIO_298 * kH_kD:.3f} (K_H/K_D = 0.915), PIE = {pie:.4f}"
    print(line, flush=True)
    out.write(line + "\n")
    out.close()

def all_modes_header(isotopologues):
    names = {"PhCH2OH": "HH", "PhCD2OH": "DD", "PhCHDOH_Htr": "Htr", "PhCDHOH_Dtr": "Dtr"}
    line = f"{'modes':>7}"
    for iso in isotopologues:
        line += f" {'w ' + names[iso]:>11}"
    for iso in isotopologues:
        line += f" {'k ' + names[iso]:>12}"
    for iso in isotopologues:
        line += f" {'xi ' + names[iso]:>7}"
    if isotopologues == ISOTOPOLOGUES:
        line += f" {'kH/kD':>8} {'PIE':>8}"
    return line

def all_modes_line(modes, res, T, isotopologues):
    '''
    Method for writing one table line, isotope effects are written only for all four isotopologues
    Input:
        - modes - explicit modes
        - res - list of results in the order of isotopologues
        - T - temperature, K
        - isotopologues - list of isotopologues
    '''
    line = f"{'_'.join(str(i) for i in modes):>7}"
    for r in res:
        line += f" {'/'.join(f'{w:.0f}' for w in r['freq']):>11}"
    for r in res:
        line += f" {r['k']:12.4e}"
    for r in res:
        line += f" {r['ratio_plateau']:7.4f}"
    if isotopologues == ISOTOPOLOGUES:
        kH_kD, pie = isotope_effects(res, T)
        line += f" {kH_kD:8.4f} {pie:8.4f}"
    return line

def all_modes_table(variant, T, folder, isotopologues):
    '''
    Method for choosing the name of the table, calculations for a part of isotopologues have their own tables
    '''
    name = variant
    if isotopologues != ISOTOPOLOGUES:
        name += "_" + "_".join(isotopologues)
    return os.path.join(folder, f"{name}_T{T:.0f}.out")

def MAIN_ALL_LIN(T, folder="all_diag", isotopologues=ISOTOPOLOGUES):
    '''
    Method for computation of dynamics with one explicit mode, for all modes in order
    Finished isotopologues are read from .npz, so the calculation can be continued after a stop
    Input:
        - T - temperature, K
        - folder - folder for results
        - isotopologues - list of isotopologues, for example ["PhCH2OH"] (all by default)
    '''
    os.makedirs(folder, exist_ok=True)
    DATA = np.load("data.npz")
    lines = [f"all_diag, T = {T:.0f} K; w - frequencies at TS, cm-1", all_modes_header(isotopologues)]

    for modes in get_mode_sets("all_diag"):
        res = []
        for isotopologue in isotopologues:
            path = os.path.join(folder, f"cff_{modes[0]}_{isotopologue}_T{T:.0f}.npz")
            if not os.path.exists(path):
                print(f"mode {modes[0]}, {isotopologue}", flush=True)
                params = PARAMETERS("all_diag", isotopologue, modes)
                params["T"] = T
                grid = GRID_FOR_ISOTOPOLOGUE(DATA, params)
                r = DYNAMICS(grid, params)
                freq = np.sqrt(grid["nu_explicit"]) * HARTREE_TO_CM
                np.savez(path, T=T, freq=freq, **r)
            res.append(dict(np.load(path)))

        lines.append(all_modes_line(modes, res, T, isotopologues))
        print(lines[-1], flush=True)
        save_lines(lines, all_modes_table("all_diag", T, folder, isotopologues))

def MAIN_ALL_CROSS(T, folder="all_cross", isotopologues=ISOTOPOLOGUES, memory_GB=20.0):
    '''
    Method for computation of dynamics with two explicit modes, for all pairs in order
    The contracted basis is used (requires run_nozpe.py in the current folder)
    Finished isotopologues are read from .npz, so the calculation can be continued after a stop
    Input:
        - T - temperature, K
        - folder - folder for results
        - isotopologues - list of isotopologues, for example ["PhCH2OH"] (all by default)
        - memory_GB - pairs which need more memory for LU are skipped
    '''
    # full grid at |s| < S_FULL, N_T transverse states at other points
    os.environ["S_FULL"] = "50"
    os.environ["N_T"] = "50"
    rn = load_run_nozpe()

    os.makedirs(folder, exist_ok=True)
    DATA = np.load("data.npz")
    lines = [f"all_cross, T = {T:.0f} K; w - frequencies at TS, cm-1", all_modes_header(isotopologues)]

    for modes in get_mode_sets("all_cross"):
        res = []
        for isotopologue in isotopologues:
            path = os.path.join(folder, f"cff_{modes[0]}_{modes[1]}_{isotopologue}_T{T:.0f}.npz")
            if not os.path.exists(path):
                params = PARAMETERS("all_cross", isotopologue, modes)
                params["T"] = T
                grid = GRID_FOR_ISOTOPOLOGUE(DATA, params)

                # LU: 3 dense matrices for each point s with the full grid
                n_q = len(grid["q_grids"][0]) * len(grid["q_grids"][1])
                n_full = 2 * rn.S_FULL / params["H_S"]
                need_GB = 3 * n_full * n_q**2 * 8 / 1e9
                if need_GB > memory_GB:
                    print(f"modes {modes}, {isotopologue}: {need_GB:.0f} GB, skipped", flush=True)
                    break

                print(f"modes {modes}, {isotopologue}", flush=True)
                r = rn.dynamics_contracted(grid, params)
                I_plus, I_minus = positive_negative_parts(r["cff"], r["t"], r["i_p"])
                np.savez(
                    path,
                    E=r["E"],
                    F_E=r["F_E"],
                    E_low=r["E_low"],
                    weight_C=r["weight_C"],
                    t=r["t"],
                    C_ff=r["cff"],
                    I=r["cff_int"],
                    gamma=r["gamma"],
                    i_p=r["i_p"],
                    t_p=r["t_p"],
                    I_tp=r["I_tp"],
                    I_plus=I_plus,
                    I_minus=I_minus,
                    ratio_plateau=r["I_tp"] / I_plus,
                    Q_C=r["Q_C"],
                    Q_r=r["Q_r"],
                    eps=r["eps"],
                    k=r["I_tp"] / r["Q_C"],
                    M=r["M"],
                    T=T,
                    freq=np.sqrt(grid["nu_explicit"]) * HARTREE_TO_CM
                )
            res.append(dict(np.load(path)))

        if len(res) == len(isotopologues):
            lines.append(all_modes_line(modes, res, T, isotopologues))
            print(lines[-1], flush=True)
            save_lines(lines, all_modes_table("all_cross", T, folder, isotopologues))

def pair_vector_grid(grid_all, i, j, coupling=True):
    '''
    Method for building the grid with one explicit coordinate Q_m along e_m = (e_i + e_j) / sqrt(2)
        V = E_el + 1/2 K_mm Q_m^2,  K_mm = 1/2 (K_ii + K_jj) + K_ij
        kappa_m = (kappa_i + kappa_j) / sqrt(2)
    For i = j the coordinate is the mode itself
    Input:
        - grid_all - grid with all modes explicit, so there is no bath ZPE in E_grid
        - i, j - numbers of modes (from 1)
        - coupling - False: the same coordinate without K_ij
    Output:
        - grid - dictionary with grids
    '''
    K = grid_all["K_AA_grid"]
    kappa = grid_all["kappa_grid"]
    i = i - 1
    j = j - 1

    if i == j:
        K_mm = K[:, i, i]
        kappa_m = kappa[:, i]
        nu = grid_all["nu_explicit"][[i]]
    else:
        K_mm = 0.5 * (K[:, i, i] + K[:, j, j])
        if coupling:
            K_mm = K_mm + K[:, i, j]
        kappa_m = (kappa[:, i] + kappa[:, j]) / np.sqrt(2.0)
        nu = grid_all["nu_explicit"][[i, j]]

    grid = dict(grid_all)
    grid["K_AA_grid"] = K_mm[:, None, None]
    grid["kappa_grid"] = kappa_m[:, None]
    grid["q_grids"] = q_grids_by_rule(grid["K_AA_grid"])
    grid["nu_explicit"] = nu
    return grid

def grids_no_zpe(isotopologues):
    '''
    Method for building grids with all modes explicit, there is no bath ZPE in E_grid
    Output:
        - grids_all - {isotopologue: grid}, input for pair_vector_grid
    '''
    DATA = np.load("data.npz")
    grids_all = {}
    for isotopologue in isotopologues:
        params = PARAMETERS("all_diag", isotopologue, list(range(1, 48)))
        grids_all[isotopologue] = GRID_FOR_ISOTOPOLOGUE(DATA, params)
    return grids_all

def dynamics_no_zpe(grid, isotopologue, T, path):
    '''
    Method for computation of dynamics on the grid from pair_vector_grid
    The result is saved to path, a finished calculation is read from it
    Output:
        - r - dictionary from DYNAMICS
    '''
    if not os.path.exists(path):
        print(path, flush=True)
        params = PARAMETERS("all_diag", isotopologue, [1])        # one explicit coordinate
        params["T"] = T

        # energy window: 2700 cm-1 above the barrier
        V_a = grid["E_grid"] + 0.5 * np.sqrt(grid["K_AA_grid"][:, 0, 0])
        params["E_CUT_CM"] = (np.max(V_a) - np.min(V_a)) * HARTREE_TO_CM + 2700.0

        r = DYNAMICS(grid, params)
        freq = np.sqrt(grid["nu_explicit"]) * HARTREE_TO_CM
        np.savez(path, T=T, freq=freq, **r)
    return dict(np.load(path))

def MAIN_ALL_DIAG_NO_ZPE(T, folder="all_diag_no_zpe", isotopologues=ISOTOPOLOGUES):
    '''
    Method for computation of dynamics for the diagonal of the hessian (modes 3 - 47) without ZPE
        V = E_el + 1/2 K_ii Q_i^2
    Input:
        - T - temperature, K
        - folder - folder for results
        - isotopologues - list of isotopologues, for example ["PhCH2OH"] (all by default)
    '''
    os.makedirs(folder, exist_ok=True)
    grids_all = grids_no_zpe(isotopologues)
    lines = [f"diagonal, no zpe, T = {T:.0f} K; w - frequencies at TS, cm-1", all_modes_header(isotopologues)]

    for i in range(3, 48):
        res = []
        for isotopologue in isotopologues:
            grid = pair_vector_grid(grids_all[isotopologue], i, i)
            path = os.path.join(folder, f"cff_diag_no_zpe_{i}_{isotopologue}_T{T:.0f}.npz")
            res.append(dynamics_no_zpe(grid, isotopologue, T, path))

        lines.append(all_modes_line([i], res, T, isotopologues))
        print(lines[-1], flush=True)
        save_lines(lines, all_modes_table("diag_no_zpe", T, folder, isotopologues))

def MAIN_ALL_PAIR_VECTORS(T, folder="all_pair_vectors", isotopologues=ISOTOPOLOGUES, coupling=True):
    '''
    Method for computation of dynamics for all pairs of modes i < j (modes 3 - 47) without ZPE,
    one explicit coordinate for each pair (see pair_vector_grid)
    Input:
        - T - temperature, K
        - folder - folder for results
        - isotopologues - list of isotopologues, for example ["PhCH2OH"] (all by default)
        - coupling - False: without K_ij, for comparison
    '''
    os.makedirs(folder, exist_ok=True)
    grids_all = grids_no_zpe(isotopologues)
    tag = "pair_vectors"
    if not coupling:
        tag += "_no_Kij"
    lines = [f"{tag}, no zpe, T = {T:.0f} K; w - frequencies of modes i/j at TS, cm-1", all_modes_header(isotopologues)]

    for i in range(3, 48):
        for j in range(i + 1, 48):
            res = []
            for isotopologue in isotopologues:
                grid = pair_vector_grid(grids_all[isotopologue], i, j, coupling)
                path = os.path.join(folder, f"cff_{tag}_{i}_{j}_{isotopologue}_T{T:.0f}.npz")
                res.append(dynamics_no_zpe(grid, isotopologue, T, path))

            lines.append(all_modes_line([i, j], res, T, isotopologues))
            print(lines[-1], flush=True)
            save_lines(lines, all_modes_table(tag, T, folder, isotopologues))


if __name__ == "__main__":

    # specify the calculation:
    #   "scan_s0"    - scan of dividing surface
    #   "scan_T"     - full dynamics at each T
    #   "saved_T"    - dynamics at each T from saved E and F_E
    #   "contracted" - contracted basis (requires run_nozpe.py)
    temperatures = [273.0, 298.0, 325.0, 350.0, 375.0]
	
    r = SCAN_T("zpve", temperatures, folder)

    print(f"{r}")

    if calc == "scan_s0":
        VARIATE("zpve", 298.0, "results/zpve_scan")

    elif calc == "scan_T":
        temperatures = [100.0, 125.0, 150.0, 175.0, 200.0, 225.0, 250.0, 273.0, 298.0, 325.0,
                        350.0, 373.0, 400.0, 450.0, 500.0, 625.0, 650.0, 675.0, 700.0]
        SCAN_T("zpve", temperatures, "results/zpve_test")

    elif calc == "saved_T":
        temperatures = [25.0, 75.0, 100.0, 150.0, 175.0]
        SAVED_T("585_218", temperatures, "/home/quant/arch_org_2/5_no+_bnoh/kie/code/final/results/218_585")

   
