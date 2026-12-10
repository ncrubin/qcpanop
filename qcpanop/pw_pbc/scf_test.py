"""
tests for the plane-wave scf code (qcpanop.pw_pbc)

run with:  pytest qcpanop/pw_pbc/scf_test.py
"""
import numpy as np

from pyscf.pbc import gto

from qcpanop.pw_pbc.basis import plane_wave_basis
from qcpanop.pw_pbc import scf
from qcpanop.pw_pbc.scf import uks
from qcpanop.pw_pbc.pseudopotential import _sph_harm

import pylibxc

HARTREE_TO_EV = 27.21138602


def diamond_cell(a0=6.74, charge=0, spin=0, pseudo='gth-pbe'):
    """
    two-atom diamond primitive cell; identical to ase.build.bulk('C', 'diamond', a=a0)
    """
    a = 0.5 * a0 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    atom = [['C', (0.0, 0.0, 0.0)], ['C', tuple(0.25 * a0 * np.ones(3))]]
    cell = gto.M(a=a,
                 atom=atom,
                 unit='bohr',
                 basis='gth-szv',
                 pseudo=pseudo,
                 precision=1.0e-8,
                 charge=charge,
                 spin=spin,
                 dimension=3,
                 verbose=0)
    cell.build()
    return cell


def jellium_cell():
    """
    64 bohr cubic box (omega = 2^18 a0^3); the atom only defines the box for jellium
    """
    cell = gto.M(a=np.eye(3) * 64.0,
                 atom='He 0 0 0',
                 unit='bohr',
                 basis='sto-3g',
                 pseudo='gth-pbe',
                 ke_cutoff=0.01 / HARTREE_TO_EV,
                 precision=1.0,
                 charge=0,
                 spin=0,
                 dimension=3,
                 verbose=0)
    cell.build()
    return cell


def real_space_points(basis):
    """
    Cartesian coordinates of the real-space FFT grid, r = (j / N) . a
    """
    dims = np.array(basis.real_space_grid_dim)
    j = np.stack(np.meshgrid(*[np.arange(n) for n in dims], indexing='ij'), axis=0).reshape(3, -1).T
    return (j / dims) @ np.asarray(basis.a)


# --------------------------------------------------------------------------
# full scf calculations (energies are regression values)
# --------------------------------------------------------------------------

def test_diamond_hf_gamma():
    """
    C / diamond / hf / gth-pbe / 1000 eV / gamma point (formerly run_pw_uks.py)
    """
    cell = diamond_cell()
    basis = plane_wave_basis(cell, ke_cutoff=1000 / HARTREE_TO_EV, n_kpts=[1, 1, 1])
    en, ca, cb = uks(cell, basis, xc='hf', maxiter=100, ace_exchange=True, print_level=0)
    assert np.isclose(en, -10.236907018105, atol=1e-8)


def test_jellium_hf_closed_shell():
    """
    HF jellium, 66 electrons in a 64 bohr box (formerly run_jellium.py)

    66 electrons fill the |n|^2 <= 4 shells exactly, so the plane-wave determinant
    is unique. (for an open shell, e.g., 100 electrons, the energy depends on which
    degenerate plane waves are occupied.)
    """
    cell = jellium_cell()
    basis = plane_wave_basis(cell, ke_cutoff=3.22 / HARTREE_TO_EV, n_kpts=[1, 1, 1])
    en, ca, cb = uks(cell, basis, xc='hf', jellium=True, jellium_ne=66, print_level=1)
    assert np.isclose(en, -2.485011415149, atol=1e-8)


def test_jellium_hf_cutoff_independent():
    """
    plane waves are exact HF orbitals for jellium, so once the occupied shells fit
    inside the cutoff, the energy must not depend on it
    """
    cell = jellium_cell()
    energies = []
    for cutoff in [3.22, 12.917]:
        basis = plane_wave_basis(cell, ke_cutoff=cutoff / HARTREE_TO_EV, n_kpts=[1, 1, 1])
        en, _, _ = uks(cell, basis, xc='hf', jellium=True, jellium_ne=66, print_level=1)
        energies.append(en)
    assert np.isclose(energies[0], energies[1], atol=1e-10)


def test_diamond_pbe_gamma():
    """
    C / diamond / pbe / gth-pbe / 500 eV / gamma point (exercises the GGA potential)
    """
    cell = diamond_cell()
    basis = plane_wave_basis(cell, ke_cutoff=500 / HARTREE_TO_EV, n_kpts=[1, 1, 1])
    en, _, _ = uks(cell, basis, xc='pbe', print_level=0)
    assert np.isclose(en, -10.096215241021, atol=1e-6)


def test_diamond_lda_kpoints():
    """
    C / diamond / lda (exchange only) / gth-pbe / 300 eV / 2x2x2 k-points

    (multiple k-points crashed before, and the kinetic and nonlocal pseudopotential
    energies were missing the 1/Nk weight)
    """
    cell = diamond_cell()
    basis = plane_wave_basis(cell, ke_cutoff=300 / HARTREE_TO_EV, n_kpts=[2, 2, 2])
    en, ca, cb = uks(cell, basis, xc='lda', print_level=0)
    assert len(ca) == 8
    assert np.isclose(en, -10.401564116523, atol=1e-6)


def test_diamond_lda_smearing():
    """
    fermi-dirac smearing: the returned energy is the free energy, including -TS
    """
    cell = diamond_cell()
    basis = plane_wave_basis(cell, ke_cutoff=400 / HARTREE_TO_EV, n_kpts=[1, 1, 1])
    en, _, _ = uks(cell, basis, xc='lda', kBT=1.0 / HARTREE_TO_EV, print_level=0)
    assert np.isclose(en, -9.482303658240, atol=1e-6)


def test_no_beta_electrons():
    """
    H atom (one alpha electron, no beta electrons) should run without errors
    """
    cell = gto.M(a=np.eye(3) * 8.0, atom='H 0 0 0', unit='bohr', basis='gth-szv',
                 pseudo='gth-pbe', spin=1, verbose=0)
    cell.build()
    basis = plane_wave_basis(cell, ke_cutoff=300 / HARTREE_TO_EV)
    en, ca, cb = uks(cell, basis, xc='lda', print_level=0)
    assert ca[0].shape[1] == 1
    assert cb[0].shape[1] == 0
    assert np.isclose(en, -0.461593416237, atol=1e-6)


def test_correct_num_elec():
    """
    the number of alpha and beta bands follows the charge and spin of the cell
    """
    for charge, spin in [(0, 0), (1, 1)]:
        cell = diamond_cell(charge=charge, spin=spin)
        basis = plane_wave_basis(cell, ke_cutoff=300 / HARTREE_TO_EV, n_kpts=[1, 1, 1])
        _, ca, cb = uks(cell, basis, xc='lda', maxiter=3, print_level=0)
        na = ca[0].shape[1]
        nb = cb[0].shape[1]
        assert na + nb == cell.nelectron
        assert na - nb == cell.spin


# --------------------------------------------------------------------------
# unit tests
# --------------------------------------------------------------------------

def test_format_density_for_libxc():
    """
    test the reshape that maps this code's representation of the density
    to that expected by libxc, and back
    """
    cell = diamond_cell()
    basis = plane_wave_basis(cell, ke_cutoff=300.0 / HARTREE_TO_EV, n_kpts=[1, 1, 1])
    dims = basis.real_space_grid_dim

    rng = np.random.default_rng(0)
    rho_alpha = rng.random(dims)
    rho_beta = rng.random(dims)

    # explicit loop: [alpha[0], beta[0], alpha[1], beta[1], ...]
    combined_rho = np.zeros(2 * np.prod(dims))
    count = 0
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                combined_rho[count] = rho_alpha[i, j, k]
                combined_rho[count + 1] = rho_beta[i, j, k]
                count += 2

    inp, _, _, _ = scf.get_libxc_input('lda', basis, rho_alpha, rho_beta)
    assert np.allclose(inp['rho'], combined_rho)
    assert inp['sigma'] is None

    # going back from vrho: column 0 is alpha, column 1 is beta
    vrho = rng.standard_normal((np.prod(dims), 2))
    true_alpha = np.zeros(dims)
    true_beta = np.zeros(dims)
    count = 0
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                true_alpha[i, j, k] = vrho[count, 0]
                true_beta[i, j, k] = vrho[count, 1]
                count += 1
    assert np.allclose(vrho[:, 0].reshape(dims), true_alpha)
    assert np.allclose(vrho[:, 1].reshape(dims), true_beta)


def test_spectral_gradient_nonorthogonal_cell():
    """
    FFT gradient of a smooth periodic function on the (non-orthogonal) fcc cell
    should match the analytic Cartesian gradient
    """
    cell = diamond_cell()
    basis = plane_wave_basis(cell, ke_cutoff=300 / HARTREE_TO_EV)
    dims = tuple(basis.real_space_grid_dim)
    r = real_space_points(basis)
    gvec = scf.get_fft_grid_g_vectors(basis)

    G1 = basis.b[0] + 2.0 * basis.b[2]
    G2 = basis.b[1] - basis.b[2]
    f = (np.cos(r @ G1) + 0.5 * np.sin(r @ G2)).reshape(dims)
    exact = (-np.sin(r @ G1)[:, None] * G1 + 0.5 * np.cos(r @ G2)[:, None] * G2).T.reshape((3,) + dims)

    assert np.allclose(scf.spectral_gradient(f, gvec), exact, atol=1e-10)

    # div(grad f) = laplacian f
    lap = (-np.dot(G1, G1) * np.cos(r @ G1) - 0.5 * np.dot(G2, G2) * np.sin(r @ G2)).reshape(dims)
    assert np.allclose(scf.spectral_divergence(exact, gvec), lap, atol=1e-10)


def test_gga_potential_is_functional_derivative():
    """
    the PBE potential should be the functional derivative of the PBE energy:
    dE/de [rho + e drho] = int v(r) drho(r) dr
    """
    cell = diamond_cell()
    basis = plane_wave_basis(cell, ke_cutoff=300 / HARTREE_TO_EV)
    dims = tuple(basis.real_space_grid_dim)
    r = real_space_points(basis)
    b = basis.b
    dv = basis.omega / np.prod(dims)

    rho_alpha = (0.08 + 0.03 * np.cos(r @ (b[0] + 2 * b[2])) + 0.02 * np.sin(r @ (b[0] + b[1]))).reshape(dims)
    rho_beta = (0.06 + 0.02 * np.sin(r @ (b[1] - b[2])) + 0.01 * np.cos(r @ b[2])).reshape(dims)

    fx = pylibxc.LibXCFunctional('gga_x_pbe', 'polarized')
    fc = pylibxc.LibXCFunctional('gga_c_pbe', 'polarized')
    v_alpha, v_beta = scf.get_xc_potential('pbe', basis, rho_alpha, rho_beta, fx, fc)

    def to_real_space(vg):
        tmp = np.zeros(dims, dtype='complex128')
        tmp.ravel()[basis.flat_idx] = vg
        return np.fft.fftn(tmp).real

    h = 1e-4
    for spin, v in [('alpha', v_alpha), ('beta', v_beta)]:
        drho = (0.01 * (1.0 + np.sin(r @ (b[1] + b[2])))).reshape(dims)
        if spin == 'alpha':
            ep = scf.get_xc_energy('pbe', basis, rho_alpha + h * drho, rho_beta, fx, fc)
            em = scf.get_xc_energy('pbe', basis, rho_alpha - h * drho, rho_beta, fx, fc)
        else:
            ep = scf.get_xc_energy('pbe', basis, rho_alpha, rho_beta + h * drho, fx, fc)
            em = scf.get_xc_energy('pbe', basis, rho_alpha, rho_beta - h * drho, fx, fc)
        finite_difference = (ep - em) / (2.0 * h)
        analytic = dv * np.sum(to_real_space(v) * drho)
        assert np.isclose(finite_difference, analytic, rtol=1e-6), spin


def test_exact_exchange_occupation_scaling():
    """
    the exchange energy is bilinear in the occupation numbers: f_i f_j, not (f_i f_j)^2
    """
    cell = diamond_cell()
    basis = plane_wave_basis(cell, ke_cutoff=200 / HARTREE_TO_EV)
    npw = basis.n_plane_waves_per_k[0]
    C = np.zeros((npw, 1), dtype='complex128')
    C[0, 0] = 1.0
    _, phi = scf.get_density(basis, C, 1, 1, 0, np.ones(1))
    e_full = scf.get_exact_exchange_energy(basis, phi, 1, [C], np.array([1.0]))
    e_half = scf.get_exact_exchange_energy(basis, phi, 1, [C], np.array([0.5]))
    assert np.isclose(e_half, 0.25 * e_full)


def test_smearing_entropy_term():
    kBT = 0.1
    assert scf.smearing_entropy_term([1.0, 1.0, 0.0], kBT) == 0.0
    assert np.isclose(scf.smearing_entropy_term([0.5], kBT), -kBT * np.log(2.0))
    assert scf.smearing_entropy_term([0.5], None) == 0.0


def test_spherical_harmonics_convention():
    """
    theta is the polar angle and phi is the azimuthal angle
    """
    theta, phi = 0.7, 1.3
    y11 = -np.sqrt(3.0 / (8.0 * np.pi)) * np.sin(theta) * np.exp(1j * phi)
    y20 = np.sqrt(5.0 / (16.0 * np.pi)) * (3.0 * np.cos(theta)**2 - 1.0)
    assert np.isclose(_sph_harm(1, 1, theta, phi), y11)
    assert np.isclose(_sph_harm(2, 0, theta, phi), y20)


if __name__ == "__main__":
    import sys
    tests = [(name, fn) for name, fn in list(globals().items()) if name.startswith('test_') and callable(fn)]
    for name, fn in tests:
        fn()
        print('passed:', name)
    sys.exit(0)
