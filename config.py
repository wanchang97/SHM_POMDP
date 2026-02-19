import numpy as np
import math
# ------------------------------------------------------------
# Master Configuration Dictionary
# ------------------------------------------------------------
config = {
    # --------------------------------------------------------
    # Beam Geometry & Material
    # --------------------------------------------------------
    'beam': {
        'L': 1.0,                    # Beam length (m)
        'n_elements': 10,            # Number of finite elements
        'E0': 210e9,                 # Initial Young's modulus (Pa)
        'I': 1e-6,                   # Moment of inertia (m^4)
        'A': 1e-4,                   # Cross-sectional area (m^2)
        'rho': 7800                  # Density (kg/m^3)
    },


    # --------------------------------------------------------
    # Deterioration & Maintenance Parameters
    # --------------------------------------------------------
    'deterioration': {
        'mu_A': 1.94e-4,
        'sigma_A': 0.5,
        'mu_B': 2,
        'sigma_B': 0.1,
        'mu_w': -0.005,
        'sigma_w': 0.1,
        'T': 50,
        #'N': 100,                    # 时间离散化的采样点数量 我们认为是逐年一个点
        'alpha': 0.95,               # natural deterioration
        'alpha_repair': 0.8          # repair factor
    },

    # --------------------------------------------------------
    # RL / Simulation Parameters
    # --------------------------------------------------------
    'simulation': {
        'n_steps': 50,
        'random_seed': 42,
        'actions': [0]*10,           # one action per element
    },
    'reward': {
        'maintenance_cost': 10,
        'replacement_cost': 100,
        'failure_cost': 1000,
        'health_weight': 1.0
    },
    'observation': {
        'noise_std': 0.01
    }
}

# ------------------------------------------------------------
# Derived Quantities (computed once)
# ------------------------------------------------------------
n_elements = config['beam']['n_elements']
L = config['beam']['L']

config['beam']['dx'] = L / n_elements
config['dof'] = 2 * (n_elements + 1)

# Boundary conditions: fixed at left and right ends
config['boundary_conditions'] = {
    'fixed_dofs': [0, 2*n_elements]   # displacement DOFs at ends
}

# Loads: point load at midpoint node
mid_node = math.floor(n_elements/2)
config['loads'] = {
    'point_load': {
        'node': mid_node,
        'dof': 2*mid_node,
        'value': -1000.0
    }
}

# Construct load vector
load_vector = np.zeros(config['dof'])
load_vector[config['loads']['point_load']['dof']] = config['loads']['point_load']['value']
config['loads']['load_vector'] = load_vector

# Time vector for deterioration
config['time_vector'] = np.arange(
    0, config['deterioration']['T']+1, 1)
