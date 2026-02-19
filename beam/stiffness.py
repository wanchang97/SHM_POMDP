# Static stiffness assembly
import numpy as np

def beam_element_stiffness(E,I,L_e):
    return E*I/L_e**3* np.array([
        [12, 6 * L_e, -12, 6 * L_e],
        [6 * L_e, 4 * L_e ** 2, -6 * L_e, 2 * L_e ** 2],
        [-12, -6 * L_e, 12, -6 * L_e],
        [6 * L_e, 2 * L_e ** 2, -6 * L_e, 4 * L_e ** 2]
    ])

def assemble_K(E_vector,I,L_e):
    n = len(E_vector)
    dof = 2 * (n+1)
    K = np.zeros((dof,dof))
    for i in range(n):
        k_e = beam_element_stiffness(E_vector[i],I,L_e)
        idx = 2*i
        K[idx:idx+4,idx:idx+4] += k_e
    return K