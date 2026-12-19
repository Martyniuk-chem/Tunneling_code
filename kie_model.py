import os
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh


BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "data.npz")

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

def removed_space(t, trrot): 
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

def curvature_from_tangents(tangents, s, e_explicit_list): 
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

def bath_zpe(K_ordered_list, n_explicit): 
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
def rho_init_E_half(E, T):
    '''
    Method for computation of rho^(1/2) = exp(-beta (E - E0) / 2) in the energy basis
    '''
    beta = 1.0 / (kB * T)
    w_half = np.exp(-0.5 * beta * (E - E[0]))
    rho_half = np.diag(w_half).astype(np.complex128)
    return rho_half

def flux_operator(H, s_grid, kept, E, C, hbar=1.0, s0=0.0):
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

def yamamoto_miller_E(E, F, T, t):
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
    result["ratio_plateau"] = I_tp / I_plus           # x = (I₊ + I₋) / I₊
    result["Q_C"] = Q_C
    result["Q_r"] = Q_r
    result["eps"] = eps
    result["k"] = I_tp / Q_C
    result["M"] = len(E)
    return result
    
def MAIN(variant, T, isotopologues=ISOTOPOLOGUES):
    '''
    Method for computation of dynamics for all isotopologues at temperature T
    Input:
        - variant - set of explicit modes
        - T - temperature, K
        - isotopologues - list of isotopologues, for example ["PhCH2OH"] (all by default)
    Output:
        - results - list of dictionaries from DYNAMICS in the order of isotopologues
    '''
    DATA = np.load(DATA_PATH)
    results = []
    for isotopologue in isotopologues:
        params = PARAMETERS(variant, isotopologue)
        params["T"] = T
        grid = GRID_FOR_ISOTOPOLOGUE(DATA, params)
        r = DYNAMICS(grid, params)
        results.append(r)
        np.savez(os.path.join(BASE, f"cff_{variant}_{isotopologue}_T{T:.0f}.npz"), T=T, **r)
        
    return results
    
def isotope_effects(res, T, K_RATIO):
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


#an example how to do simulation with one explicit mode
res = MAIN("585", 298.0, ISOTOPOLOGUES)
kH_kD, pie = isotope_effects(res, 298.0, K_RATIO_298)
kie = K_RATIO_298 * kH_kD
print(f"KIE = {kie}, PIE = {pie}")
   
