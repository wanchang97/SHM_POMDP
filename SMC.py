import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. SETUP ---
np.random.seed(42)
T, N = 50, 50   # 50 Years, 1 step per year
dt = 1.0
E0 = 200.0
obs_noise_std = 0.0001 # Sensor noise (m)
C_beam = 0.3 # FL^3/48I

# SMC Parameters
n_particles = 2000
# Initial Belief: All particles start at E0 (or slightly scattered)
particles = np.random.normal(E0, 1.0, n_particles)
weights = np.ones(n_particles) / n_particles

# Physical Parameters (calibrated previously)
mu_g, cv_g = 0.4, 0.5 # Simplified Gamma params for 50 steps
lam, mu_j, cv_j = 0.04, 5.0, 0.25
beta_j = mu_j * (cv_j**2); alpha_j = mu_j / beta_j

# --- 2. HELPER FUNCTIONS ---

def predict_step(particles, dt):
    """
    Move particles forward in time using Physical Deterioration Models.
    This is the 'Sequential' part of SMC.
    """
    n = len(particles)
    # 1. Gradual Deterioration (Gamma Process)
    d_grad = np.random.gamma(shape=mu_g*dt, scale=1.0, size=n)
    
    # 2. Sudden Deterioration (CPP)
    # Poisson arrival for EACH particle
    n_jumps = np.random.poisson(lam * dt, size=n)
    d_sudden = np.zeros(n)
    
    # Add jump sizes only where jumps occurred
    jump_indices = np.where(n_jumps > 0)[0]
    if len(jump_indices) > 0:
        # For simplicity in vectorized code, we sum jumps if multiple occur
        # (Detailed loop omitted for speed, approximating as sum of gammas)
        total_jumps = np.random.gamma(alpha_j, beta_j, size=len(jump_indices))
        d_sudden[jump_indices] = total_jumps
        
    # E_new = E_old - Deterioration
    new_particles = particles - d_grad - d_sudden
    return np.maximum(new_particles, 0) # Physics constraint: E >= 0

def update_step(particles, weights, z_obs):
    """
    Bayesian Update using Importance Sampling logic.
    """
    # 1. Likelihood: P(z | E_particle)
    # Predicted deflection for each particle
    w_pred = C_beam / particles
    
    # Gaussian Likelihood
    likelihoods = np.exp(-0.5 * ((z_obs - w_pred) / obs_noise_std)**2)
    
    # 2. Update Weights
    new_weights = weights * likelihoods
    
    # Normalize
    if np.sum(new_weights) == 0: new_weights = np.ones(len(weights))/len(weights)
    else: new_weights /= np.sum(new_weights)
    
    return new_weights

def resample(particles, weights):
    """
    The critical step in SMC to prevent degeneracy.
    """
    # Systematically resample based on weights
    indices = np.random.choice(np.arange(len(particles)), size=len(particles), p=weights)
    return particles[indices], np.ones(len(particles)) / len(particles)

# --- 3. RUNNING THE SIMULATION (The "Filter") ---

# Generate a "True" hidden history to test against
true_E_history = [E0]
curr_E = E0
for _ in range(N):
    d_g = np.random.gamma(mu_g, 1.0)
    d_s = np.random.gamma(alpha_j, beta_j) if np.random.rand() < lam else 0
    curr_E -= (d_g + d_s)
    true_E_history.append(curr_E)

# SMC Loop
est_mean = [E0]
est_upper = [E0]
est_lower = [E0]

print("Starting SMC Filter...")
for t in range(1, N+1):
    # A. PREDICT (Physics)
    particles = predict_step(particles, dt)
    
    # B. OBSERVE (Simulate taking a measurement every year for demo)
    # In POMDP, you would only do this if Action == Inspect
    true_state = true_E_history[t]
    z_measurement = (C_beam / true_state) + np.random.normal(0, obs_noise_std)
    
    # C. UPDATE (Bayes)
    weights = update_step(particles, weights, z_measurement)
    
    # D. ESTIMATE (For plotting)
    # Calculate mean and confidence intervals from particles
    mean_val = np.average(particles, weights=weights)
    std_val = np.sqrt(np.average((particles - mean_val)**2, weights=weights))
    
    est_mean.append(mean_val)
    est_upper.append(mean_val + 2*std_val)
    est_lower.append(mean_val - 2*std_val)
    
    # E. RESAMPLE (Prepare for next year)
    # Only resample if 'Effective Sample Size' is low (Efficiency trick)
    N_eff = 1.0 / np.sum(weights**2)
    if N_eff < n_particles / 2:
        particles, weights = resample(particles, weights)

# --- 4. PLOTTING ---
time_axis = np.arange(N+1)
plt.figure(figsize=(12, 6))

plt.plot(time_axis, true_E_history, 'r-', linewidth=2, label='True Hidden State')
plt.plot(time_axis, est_mean, 'b--', linewidth=2, label='SMC Estimate (Mean)')
plt.fill_between(time_axis, est_lower, est_upper, color='blue', alpha=0.2, label='95% Confidence')

plt.title("Sequential Monte Carlo (Particle Filter) Tracking Bridge Deterioration")
plt.xlabel("Time (Years)")
plt.ylabel("Young's Modulus (GPa)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()