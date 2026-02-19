# Natural deterioration step

import numpy as np
from beam.material import degrade_E, repair_E, replace_E


def deterioration_step(E_vector: np.ndarray,
                       actions: np.ndarray,
                       alpha: float,
                       alpha_repair: float,
                       E0: float) -> np.ndarray:
    """
    Update Young's modulus values for all elements based on deterioration model
    and agent actions. But have not consider the time effect

    Actions:
        0 = do nothing  → natural deterioration
        1 = repair      → partial restore
        2 = replace     → full restore

    Parameters
    ----------
    E_vector : np.ndarray
        Current Young's modulus values for all elements.
    actions : np.ndarray
        Integer action array of shape (n_elements,).
        Each entry ∈ {0, 1, 2}.
    alpha : float
        Deterioration factor (0 < alpha ≤ 1).
    alpha_repair : float
        Repair factor (0 < alpha_repair < 1).
    E0 : float
        Original undamaged Young's modulus.

    Returns
    -------
    np.ndarray
        Updated Young's modulus values for all elements.
    """
    E_new = E_vector.copy()

    for i, action in enumerate(actions):
        if action == 0:
            # Natural deterioration
            E_new[i] = degrade_E(E_vector[i], alpha)
        elif action == 1:
            # Partial repair
            E_new[i] = repair_E(E_vector[i], alpha_repair, E0)
        elif action == 2:
            # Full replacement
            E_new[i] = replace_E(E0)
        else:
            raise ValueError(f"Invalid action {action} at element {i}")

    return E_new
