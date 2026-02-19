import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Plot Static Displacement
# ------------------------------------------------------------
def plot_displacement(u: np.ndarray, n_elements: int, L: float, label: str = "Displacement",ax = None):
    """
    Plot vertical displacement along the beam.

    Parameters
    ----------
    u : np.ndarray
        Displacement vector from static analysis (DOFs).
    n_elements : int
        Number of beam elements.
    L : float
        Beam length (m).
    label : str
        Curve label for legend.
    """
    # Extract vertical displacement DOFs (even indices)
    vertical_disp = u[0::2]
    x_coords = np.linspace(0, L, n_elements + 1)
    if ax is None:
        ax = plt.gca()
    ax.plot(x_coords, vertical_disp, "-o", label=label)
    ax.set_xlabel("Beam length [m]")
    ax.set_ylabel("Vertical displacement [m]")
    ax.set_title("Static Displacement Curve")
    ax.grid(True)
    ax.legend()


# ------------------------------------------------------------
# Plot Mode Shapes
# ------------------------------------------------------------
def plot_mode_shapes(full_mode_shapes: np.ndarray, n_elements: int, L: float, modes=(1, 2, 3),ax=None):
    """
    Plot selected mode shapes.

    Parameters
    ----------
    eigvecs : np.ndarray
        Eigenvectors (mode shapes) from modal analysis.
    n_elements : int
        Number of beam elements.
    L : float
        Beam length (m).
    modes : tuple
        Modes to plot (1-based index).
    """
    x_coords = np.linspace(0, L, n_elements + 1 )
    if ax is None:
        ax = plt.gca()

    for m in modes:
        # Extract vertical displacement (skip rotations)
        vertical_mode_shape = full_mode_shapes[0::2, m-1]
        # Normalize mode shape for visualization
        vertical_mode_shape_normalized = vertical_mode_shape/ np.max(np.abs(vertical_mode_shape))
        #ax.plot(x_coords, vertical_mode_shape_normalized, label=f"Mode {m}")
        ax.plot(x_coords, vertical_mode_shape, label=f"Mode {m}")

    ax.set_xlabel("Beam length [m]")
    ax.set_ylabel("Displacement")
   # ax.set_ylabel("Normalized displacement")
    ax.set_title("Mode Shapes")
    ax.grid(True)
    ax.legend()


# ------------------------------------------------------------
# Compare Before / After
# ------------------------------------------------------------
def compare_displacement(u_before: np.ndarray, u_after: np.ndarray,
                         n_elements: int, L: float, ax = None):
    """
    Compare displacement curve before and after deterioration.

    Parameters
    ----------
    u_before : np.ndarray
        Displacement vector before deterioration.
    u_after : np.ndarray
        Displacement vector after deterioration.
    n_elements : int
        Number of elements.
    L : float
        Beam length.
    """
    if ax is None:
        ax = plt.gca()

    plot_displacement(u_before, n_elements, L, label="Before deterioration")
    plot_displacement(u_after, n_elements, L, label="After deterioration")
    ax.set_title("Displacement Before vs After Deterioration")

