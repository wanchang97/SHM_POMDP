# Modal analysis (eigenvalue)
import numpy as np
from scipy.linalg import eigh
from .stiffness import assemble_K
from .mass import assemble_M


def mass_normalize_modes(eigvecs, M):
    """
    Mass-normalize the mode shapes
    parameters:
    eigvecs: numpy array
        Eigenvectors from eigenvalue solution (columns are nodes)
    M: numpy array
        Mass matrix (full or reduced)
    Returns:
    mass_normalized_modes : numpy array
        Mass-normalized mode shapes
    """
    num_modes = eigvecs.shape[1]
    mass_normalized_modes = np.zeros_like(eigvecs)

    for i in range(num_modes):
        modal_mass = eigvecs[:,i].T @ M @ eigvecs[:,i]
        mass_normalized_modes[::,i] = eigvecs[:,i]/np.sqrt(modal_mass)
    return mass_normalized_modes

def modal_analysis(E_vector, I, rho, A, dx, fixed_dofs):
    n_elements = len(E_vector) # number of elements
    total_nodes = n_elements +1 # Total nodes
    total_dofs = 2*total_nodes # Total DOFs (2 per node)

    # Assemble full matrices
    K = assemble_K(E_vector, I, dx)
    M = assemble_M(rho, A, dx, len(E_vector))

    # Identify free DOFs (removed fixed_dofs)
    free_dofs = np.setdiff1d(np.arange(K.shape[0]), fixed_dofs)
    K_red = K[np.ix_(free_dofs, free_dofs)]
    M_red = M[np.ix_(free_dofs, free_dofs)]

    # Solve reduced eigenvalue problem
    eigvals, eigvecs_red = eigh(K_red, M_red)
    freqs = np.sqrt(np.clip(eigvals, 0, None)) / (2 * np.pi)

    # Reconstruct full mode shapes (insert zeros at fixed DOFs)
    full_mode_shapes = np.zeros((total_dofs, eigvecs_red.shape[1]))
    full_mode_shapes[free_dofs, :] = eigvecs_red

    # Mass-normalize the mode shapes using the full mass matrix
    mass_normalized_modes = mass_normalize_modes(full_mode_shapes, M)

    return freqs, mass_normalized_modes #full_mode_shapes
