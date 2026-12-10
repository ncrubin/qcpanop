"""

plane wave basis information

"""

import numpy as np


from pyscf.lib.numpy_helper import cartesian_prod

from qcpanop.pw_pbc.pseudopotential import get_gth_pseudopotential_parameters

def factor_integer(n):

    i = 2
    factors=[]
    while i*i <= n:

        if n % i:
            i += 1
        else:
            n //= i
            if i not in factors:
                factors.append(i)

    if n > 1:
        if n not in factors:
            factors.append(n)

    return factors

def get_plane_wave_basis(ke_cutoff, a, b):

    """
    
    get plane wave basis functions and indices

    :param ke_cutoff: kinetic energy cutoff (in atomic units)
    :param a: lattice vectors
    :param b: reciprocal lattice vectors

    :return g: the plane wave basis
    :return g2: the square modulus of the plane wave basis
    :return miller: miller indices
    :return reciprocal_max_dim: maximum dimensions for reciprocal basis
    :return real_space_grid_dim: real-space grid dimensions
    :return miller_to_g: maps the miller indices to the index of G 

    
    """

    # estimate maximum values for the miller indices (for density)
    reciprocal_max_dim_1 = int( np.ceil( (np.sqrt(2.0*4.0*ke_cutoff) / (2.0 * np.pi) ) * np.linalg.norm(a[0]) + 1.0))
    reciprocal_max_dim_2 = int( np.ceil( (np.sqrt(2.0*4.0*ke_cutoff) / (2.0 * np.pi) ) * np.linalg.norm(a[1]) + 1.0))
    reciprocal_max_dim_3 = int( np.ceil( (np.sqrt(2.0*4.0*ke_cutoff) / (2.0 * np.pi) ) * np.linalg.norm(a[2]) + 1.0))

    # build all possible sets of miller indices (same ordering as nested i, j, k loops)
    ivals = np.arange(-reciprocal_max_dim_1, reciprocal_max_dim_1+1)
    jvals = np.arange(-reciprocal_max_dim_2, reciprocal_max_dim_2+1)
    kvals = np.arange(-reciprocal_max_dim_3, reciprocal_max_dim_3+1)
    ijk_vals = cartesian_prod([ivals, jvals, kvals])

    # G = i * b[0] + j * b[1] + k * b[2] and |G|^2
    gvals = ijk_vals @ np.asarray(b)
    g2vals = np.einsum('ix,ix->i', gvals, gvals)

    # ke_cutoff for density is 4 times ke_cutoff for orbitals
    mask = g2vals / 2.0 <= 4.0 * ke_cutoff

    g = gvals[mask]
    g2 = g2vals[mask].astype('complex128')
    miller = ijk_vals[mask].astype('int')

    # reciprocal_max_dim contains the maximum dimension for reciprocal basis
    reciprocal_max_dim = [int(np.amax(miller[:, 0])), int(np.amax(miller[:, 1])), int(np.amax(miller[:, 2]))]

    # real_space_grid_dim is the real space grid dimensions
    real_space_grid_dim = [2 * reciprocal_max_dim[0] + 1, 2 * reciprocal_max_dim[1] + 1, 2 * reciprocal_max_dim[2] + 1]

    # miller_to_g maps the miller indices to the index of G
    miller_to_g = np.ones(real_space_grid_dim, dtype = 'int')
    miller_to_g[miller[:, 0] + reciprocal_max_dim[0], miller[:, 1] + reciprocal_max_dim[1], miller[:, 2] + reciprocal_max_dim[2]] = np.arange(len(g))

    #increment the size of the real space grid until it is FFT-ready (only contains factors of 2, 3, or 5)
    for i in range( len(real_space_grid_dim) ):
        union_factors = np.union1d( factor_integer(real_space_grid_dim[i]), [2, 3, 5])
        while len(union_factors) > 3:
            real_space_grid_dim[i] += 1
            union_factors = np.union1d( factor_integer(real_space_grid_dim[i]), [2, 3, 5])

    return g, g2, miller, reciprocal_max_dim, real_space_grid_dim, miller_to_g

def get_SI(cell, Gv=None):

    """
    Calculate the structure factor for all atoms; see MH (3.34).

    Args:
        Gv : (N,3) array
            G vectors

    Returns:
        SI : (natm, ngs) ndarray, dtype=np.complex128
            The structure factor for each atom at each G-vector.
    """

    if Gv is None:
        Gv = cell.get_Gv()
    coords = cell.atom_coords()
    SI = np.exp(-1j*np.dot(coords, Gv.T))
    return SI

# plane wave basis information
class plane_wave_basis():

    def __init__(self, cell, ke_cutoff = 18.374661240427326, n_kpts = [1, 1, 1], 
            nl_pp_use_legendre = False, approximate_nl_pp = False):

        """

        plane wave basis information

        :param cell: the unit cell
        :param ke_cutoff: kinetic energy cutoff (in atomic units), default = 500 eV
        :param n_kpts: number of k-points
        :param nl_pp_use_legendre: use sum rule expression for spherical harmonics?
        :param approximate_nl_pp: include only one projector per angular momentum

        members:

        g: plane waves
        g2: square modulus of plane waves
        miller: the miller labels for plane waves, 
        reciprocal_max_dim: the maximum dimensions of the reciprocal basis,
        real_space_grid_dim: the number of real-space grid points, and 
        miller_to_g: a map between miller indices and a single index identifying the basis function
        n_plane_waves_per_k: number of plane wave basis functions per k-point
        kg_to_g: a map between basis functions for a given k-point and the original set of plane wave basis functions
        SI: structure factor
        use_pseudopotential: use a pseudopotential for all atoms?
        gth_params: GTH pseudopotential parameters
        omega: the unit cell volume
        kpts: the k-points
        ke_cutoff: kinetic energy cutoff (atomic units)
        n_kpts: number of k-points
        charge: charge
        a: lattice vectors

        """

        a = cell.a
        self.a = a

        h = cell.reciprocal_vectors()
        self.b = np.asarray(h)

        self.nl_pp_use_legendre = nl_pp_use_legendre
        self.approximate_nl_pp = approximate_nl_pp

        # get k-points
        self.kpts = cell.make_kpts(n_kpts, wrap_around = True)

        g, g2, miller, reciprocal_max_dim, real_space_grid_dim, miller_to_g = get_plane_wave_basis(ke_cutoff, a, h)
        n_plane_waves_per_k, kg_to_g = get_plane_waves_per_k(ke_cutoff, self.kpts, g)
        SI = get_SI(cell,g)

        self.g = g
        self.g2 = g2
        self.miller = miller
        self.reciprocal_max_dim = reciprocal_max_dim
        self.real_space_grid_dim = real_space_grid_dim
        self.miller_to_g = miller_to_g
        self.n_plane_waves_per_k = n_plane_waves_per_k
        self.kg_to_g = kg_to_g
        self.SI = SI
        self.ke_cutoff = ke_cutoff
        self.n_kpts = n_kpts

        self.use_pseudopotential = False
        if cell.pseudo is not None :
            self.use_pseudopotential = True

        self.gth_params = None
        if ( self.use_pseudopotential ):
            self.gth_params = get_gth_pseudopotential_parameters(cell)

            # only one projector per angular momentum?
            if self.approximate_nl_pp :
                for center in range (0, len(cell._atom)):
                    for l in range (0, 3):
                        for i in range (0, 3):
                            for j in range (0, 3):
                                if i == j and i == 0 :
                                    continue
                                self.gth_params[center].hgth[l, i, j] = 0.0

        self.omega = np.linalg.det(cell.a)

        self.charge = cell.charge

        # precompute FFT[1/|r-r'|/g2]
        self.inv_g2 = np.zeros_like(self.g2)
        mask = self.g2 != 0.0
        self.inv_g2[mask] = 1.0 / self.g2[mask]

        # precompute flat index in FFT grid ordering for each compact G index
        # (negative miller indices wrap around, as in get_miller_indices)
        wrapped = np.mod(self.miller, np.asarray(self.real_space_grid_dim))
        self.flat_idx = np.ravel_multi_index(tuple(wrapped.T), self.real_space_grid_dim).astype(np.int64)

        # precompute linear grid indices for each k-point
        self.grid_idx_k = []
        for kid in range ( len(self.kpts) ):
            self.grid_idx_k.append(self.flat_idx[self.kg_to_g[kid, :self.n_plane_waves_per_k[kid]]])



def get_plane_waves_per_k(ke_cutoff, k, g):

    """
   
    get dimension of plane wave basis for each k-point and a map between these
    the plane wave basis functions for a given k-point and the original list of plane waves

    :param ke_cutoff: the kinetic energy cutoff (in atomic units)
    :param k: the list of k-points
    :param g: the list plane wave basis functions
    :return n_plane_waves_per_k: the number of plane wave basis functions for each k-point
    :return n_plane_waves_per_k: the number of plane wave basis functions for each k-point

    """

    # n_plane_waves_per_k has dimension len(k) and indicates the number of orbital G vectors for each k-point
    # kg_to_g maps basis for specific k-point to original plane wave basis (padded to the largest k-point basis)
    in_sphere = []
    for i in range(len(k)):
        kg = k[i] + g
        kg2 = np.einsum('ix,ix->i', kg, kg)
        in_sphere.append(np.where(kg2 / 2.0 <= ke_cutoff)[0])

    n_plane_waves_per_k = np.array([len(idx) for idx in in_sphere], dtype = 'int')

    kg_to_g = np.ones((len(k), np.amax(n_plane_waves_per_k)), dtype = 'int')
    for i in range(len(k)):
        kg_to_g[i, :n_plane_waves_per_k[i]] = in_sphere[i]

    return n_plane_waves_per_k, kg_to_g


def get_miller_indices(idx, basis):

    """

    get miller indices from composite label

    :param idx: composite index
    :param basis: plane wave basis information

    :return m1: miller index 1
    :return m2: miller index 2
    :return m3: miller index 3

    """

    m1 = basis.miller[idx,0]
    m2 = basis.miller[idx,1]
    m3 = basis.miller[idx,2]

    if m1 < 0:
        m1 = m1 + basis.real_space_grid_dim[0]
    if m2 < 0:
        m2 = m2 + basis.real_space_grid_dim[1]
    if m3 < 0:
        m3 = m3 + basis.real_space_grid_dim[2]

    return m1, m2, m3

