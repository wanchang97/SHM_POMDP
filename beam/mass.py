# Mass matrix for modal analysis
import numpy as np
def beam_element_mass(rho,A,L_e): # depends on the density rho and geometry A, L
    # If we the deterioration does not change mass properties (ie corrosion, cracking, stiffness degradation without mass loass), then M stays constant
    # If the deterioration represents material loss, which will affect the density, the cross section etc, then the Mass matrix will also change
    m = rho*A*L_e /420
    return m  * np.array([
        [156, 22*L_e, 54, -13*L_e],
        [22*L_e, 4*L_e**2, 13*L_e, -3*L_e**2],
        [54, 13*L_e, 156, -22*L_e],
        [-13*L_e, -3*L_e**2, -22*L_e, 4*L_e**2]
    ])

def assemble_M(rho,A,L_e,n_elements):
    dof = 2 * (n_elements + 1)
    M = np.zeros((dof, dof))
    for i in range(n_elements):
        m_e = beam_element_mass(rho,A,L_e)
        idx = 2*i
        M[idx:idx+4 , idx:idx+4] += m_e
    return M