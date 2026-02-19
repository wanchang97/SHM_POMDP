# Static analysis solver
import numpy as np
from .stiffness import assemble_K

def apply_boundary_conditions(K, f, fixed_dofs):
    all_dofs = np.arange(K.shape[0])
    free_dofs = np.setdiff1d(all_dofs, fixed_dofs)
    K_reduced = K[np.ix_(free_dofs, free_dofs)]
    f_reduced = f[free_dofs]
    return K_reduced, f_reduced, free_dofs

def static_solve(E_vector, I, dx, load_vector, fixed_dofs):
    K = assemble_K(E_vector, I, dx)
    K_red, f_red, free_dofs = apply_boundary_conditions(K, load_vector, fixed_dofs)
    u = np.zeros(K.shape[0])
    u[free_dofs] = np.linalg.solve(K_red, f_red)
    return u
