import numpy as np

# Import from our modules
from beam.solver_static import static_solve
from beam.solver_modal import modal_analysis
from beam.material import initial_E
from env.deterioration import deterioration_step


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
import config0
# ------------------------------------------------------------
# Simulation Run
# ------------------------------------------------------------
if __name__ == "__main__":
    # Initial material properties
    E_vector = initial_E(config0.n_elements, config0.E0)

    print("=== Initial State ===")
    u_before = static_solve(E_vector, config0.I, config0.dx, config0.load_vector, config0.fixed_dofs)
    midpoint_disp = u_before[2*config0.mid_node]
    freqs, _ = modal_analysis(E_vector, config0.I, config0.rho, config0.A, config0.dx,config0.fixed_dofs)

    print(f"Midpoint displacement: {midpoint_disp:.6e} m")
    print(f"First 3 natural frequencies [Hz]: {freqs[:3]}")

    # Apply deterioration step
    E_vector = deterioration_step(E_vector, config0.actions, config0.alpha, config0.alpha_repair, config0.E0)

    print("\n=== After One Deterioration Step ===")
    u_after = static_solve(E_vector, config0.I, config0.dx, config0.load_vector, config0.fixed_dofs)
    midpoint_disp = u_after[2*config0.mid_node]
    freqs, eigvecs = modal_analysis(E_vector, config0.I, config0.rho, config0.A, config0.dx,config0.fixed_dofs)

    print(f"Midpoint displacement: {midpoint_disp:.6e} m")
    print(f"First 3 natural frequencies [Hz]: {freqs[:3]}")

import matplotlib
matplotlib.use("TkAgg")   # or "QtAgg" if you have PyQt installed
import matplotlib.pyplot as plt
from utils.plotting import plot_displacement, plot_mode_shapes, compare_displacement

# After running static and modal analysis...
# Create separate figures and axes explicitly
# Figure 1: Static displacement (initial)
# fig1, ax1 = plt.subplots()
# Plot static displacement
# plot_displacement(u_before, config.n_elements, config.L,ax = ax1)
# plt.show(block=False) # Show immediately without blocking

# Plot static displacement before/after
fig2,ax2 = plt.subplots()
compare_displacement(u_before, u_after, config0.n_elements, config0.L,ax=ax2)
plt.show(block=False)
# Plot first 3 mode shapes (after deterioration)
fig3,ax3 = plt.subplots()
plot_mode_shapes(eigvecs, config0.n_elements, config0.L, modes=(1, 2, 3),ax=ax3)
plt.show()

########### Convergence of the modal superposition to the static solution
def approximate_static_with_modes(load_vector, mode_shapes, frequencies, n_modes):
    # Approximate static displacement using modal superposition
    # Mass matrix is identity matrix if modes are mass-normalized
    # For simplicity, assume mass-normalized modes
    static_approx = np.zeros_like(load_vector)
    for i in range(n_modes):
        # Modal participation factor: φ_i^T * F / ω_i^2
        participation = mode_shapes[:, i] @ load_vector / (2 * np.pi * frequencies[i]) ** 2
        static_approx += participation * mode_shapes[:, i]
    return static_approx
# In your main code:
n_modes_to_use = 10  # Number of modes to include in approximation

# Extract just the displacement DOFs for comparison
static_approx = approximate_static_with_modes(
    config0.load_vector, eigvecs, freqs, n_modes_to_use
)
# Compare with exact static solution
plt.figure()
vertical_disp_exact = u_after[0::2]
vertical_disp_approx = static_approx[0::2]
x_coords = np.linspace(0, config0.L, config0.n_elements + 1)

plt.plot(x_coords, vertical_disp_exact, 'o-', label='Exact static solution')
plt.plot(x_coords, vertical_disp_approx, 's--', label=f'Approximation with {n_modes_to_use} modes')
plt.xlabel('Beam length [m]')
plt.ylabel('Vertical displacement [m]')
plt.title('Comparison: Exact vs Modal Approximation')
plt.legend()
plt.grid(True)
plt.show()
