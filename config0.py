# Global settings and parameters
"""
Global configuration file for SHM-POMDP Beam Example.
Defines physical properties, discretization, and deterioration parameters.
"""

# ------------------------------------------------------------
# Beam Geometry & Material
# ------------------------------------------------------------
L = 1.0                 # Beam length (m)
n_elements = 10         # Number of finite elements
E0 = 210e9              # Initial Young's modulus (Pa)
I = 1e-6                # Moment of inertia (m^4)
A = 1e-4                # Cross-sectional area (m^2)
rho = 7800              # Density (kg/m^3)

# Discretization
dx = L / n_elements     # Element length (m)

# ------------------------------------------------------------
# Boundary Conditions & Loads
# ------------------------------------------------------------
# fixed_dofs = [0, 1]     # Fixed at left end (displacement + rotation)
fixed_dofs = [0,2*n_elements] # fixed at left and right end (displacement)

# Example load vector (point load at midpoint)
import numpy as np
dof = 2 * (n_elements + 1)
load_vector = np.zeros(dof)
mid_node = n_elements // 2
load_vector[2*mid_node] = -1000.0  # -1000 N downward

# ------------------------------------------------------------
# Deterioration & Maintenance Parameters
# ------------------------------------------------------------
muA = 1.94e-4
sigmaA = 0.5
muB = 2
sigmaB = 0.1
muw = -0.005
sigmaw = 0.1
T = 50
N = 100
time_vector = np.linspace(0,T,N)

alpha = 0.95            # Natural deterioration factor per step (do nothing)
alpha_repair = 0.8      # Repair factor (closer to 0 → stronger repair)

# ------------------------------------------------------------
# RL / Simulation Parameters
# ------------------------------------------------------------
n_steps = 50            # Number of simulation steps
random_seed = 42        # Random seed for reproducibility

actions = [0]*n_elements   # All elements: action=0 (do nothing)