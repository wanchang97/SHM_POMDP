# E,I,A, deterioration models including the gradual and sudden deterioration?
import numpy as np

# ------------------------------------------------------------
# Material Initialization
# ------------------------------------------------------------

def initial_E(n_elements: int, E0: float) -> np.ndarray:
    """
    Initialize the Young's modulus vector for all elements.

    Parameters
    ----------
    n_elements : int
        Number of beam elements.
    E0 : float
        Initial (undamaged) Young's modulus.

    Returns
    -------
    np.ndarray
        Array of length n_elements with all values = E0.
    """
    return np.full(n_elements, E0)


# ------------------------------------------------------------
# Deterioration / Repair / Replacement Models
# ------------------------------------------------------------
def gradualdeterioration_process(muA, sigmaA, muB, sigmaB, muw, sigmaw, T, N, num_realizations=1):
    """
        Simulate a gradual deterioration process with given parameters over time.

        Parameters:
        - A ~ lognormal(muA, sigmaA)
        - B ~ normal(muB, sigmaB)
        - w ~ normal(muw, sigmaw)
        - T (float): Total time span (years)
        - N (int): Number of time steps
        - num_realizations (int): Number of sample paths (realizations) to generate.

        Returns:
        - t_vals (numpy array): Time steps
        - X_vals (numpy array): (num_realizations, N) Gradual deterioration realizations
        """
    deltaT = T / N  # Time step size
    # t_vals = np.linspace(0, T, N)  # Time vector
    X_vals = np.zeros((num_realizations, N))  # Store multiple realizations

    for i in range(num_realizations):
        # Sample A, B, w once per realization not changing with time step
        A = np.random.lognormal(mean=muA, sigma=sigmaA)
        B = np.random.normal(muB, sigmaB)
        w = np.random.normal(muw, sigmaw)

        increments = np.zeros(N - 1)
        for j in range(1, N):
            increments[j - 1] = A * B * np.power(j * deltaT, B - 1) * np.exp(w) * deltaT

        X_vals[i, 1:] = np.cumsum(increments)  # Accumulate increments

    return X_vals


def gamma_process(theta, nu, T, N, num_realizations=1):
    """
    Simulates a Gamma process with rate theta and scale nu over time. Alternative way to generate gradual deterioration process

    Parameters:
    theta (float): Shape parameter (controls expected degradation rate per unit time).
    nu (float): Scale parameter (controls variability).
    T (float): Total time duration.
    N (int): Number of time steps.
    num_realizations (int): Number of sample paths (realizations) to generate.

    Returns:
    t_vals (numpy array): Time steps.
    X_vals (numpy array): Gamma process realizations (num_realizations, N).
    """
    deltaT = T / N  # Time step size
    t_vals = np.linspace(0, T, N)  # Time vector

    X_vals = np.zeros((num_realizations, N))  # Store multiple realizations
    for i in range(num_realizations):
        increments = np.random.gamma(shape=theta * deltaT, scale=nu, size=N - 1)  # Gamma increments
        X_vals[i, 1:] = np.cumsum(increments)  # Accumulate increments

    return t_vals, X_vals


def simulate_poisson_process(lambda_rate, T):
    """Simulates a Poisson process with rate lambda_rate up to time T."""
    event_times = []
    t = 0  # Start time

    while t < T:
        interarrival_time = np.random.exponential(1 / lambda_rate)  # Generate interarrival time
        t += interarrival_time  # Compute next event time
        if t < T:
            event_times.append(t)

    return np.array(event_times)  # Convert list to NumPy array for easier handling

def suddendeterioration_process(lambda_rate, muX, sigmaX, T, num_realizations=1):
    """
    Simulate a compound Poisson process (CPP) for sudden deterioration.

    Parameters:
    lambda_rate (float): Rate of occurrences (Poisson process intensity).
    muX (float): Mean of lognormal jump sizes.
    sigmaX (float): Standard deviation of lognormal jump sizes.
    T (float): Total time span in years.
    num_realizations (int): Number of sample paths to generate.

    Returns:
    t_vals (list of np.arrays): List of event time arrays for each realization.
    X_vals (list of np.arrays): List of cumulative deterioration arrays.
    """
    t_vals = []  # List to store time arrays
    X_vals = []  # List to store deterioration arrays
    alpha = muX ** 2 / sigmaX ** 2
    beta = sigmaX ** 2 / muX

    for _ in range(num_realizations):
        event_times = simulate_poisson_process(lambda_rate, T)  # Generate event times
        # deltaX = np.random.lognormal(muX, sigmaX, size=len(event_times))  # Jump magnitudes ~ lognormal
        deltaX = np.random.gamma(alpha, beta, size=len(event_times))  # Jump magnitudes
        X = np.insert(np.cumsum(deltaX), 0, 0)  # Cumulative sum of jumps, start at 0
        times = np.insert(event_times, 0, 0)  # Insert t=0 at the start

        t_vals.append(times)
        X_vals.append(X)

    return t_vals, X_vals
def degrade_E(E_value: float, alpha: float) -> float:
    """
    Natural deterioration model (exponential-like).

    E_new = alpha * E_old

    Parameters
    ----------
    E_value : float
        Current Young's modulus.
    alpha : float
        Deterioration factor (0 < alpha <= 1).
        Smaller alpha → faster degradation.

    Returns
    -------
    float
        Updated Young's modulus.
    """
    return alpha * E_value


def repair_E(E_value: float, alpha_repair: float, E0: float) -> float:
    """
    Partial repair model. Restores stiffness towards E0,
    but not fully.

    E_new = E_value + (1 - alpha_repair) * (E0 - E_value)

    Parameters
    ----------
    E_value : float
        Current Young's modulus.
    alpha_repair : float
        Repair factor (0 < alpha_repair < 1).
        Smaller → stronger repair.
    E0 : float
        Original undamaged modulus.

    Returns
    -------
    float
        Partially restored modulus.
    """
    return E_value + (1 - alpha_repair) * (E0 - E_value)


def replace_E(E0: float) -> float:
    """
    Full replacement model. Resets to original undamaged E0.

    Parameters
    ----------
    E0 : float
        Original undamaged modulus.

    Returns
    -------
    float
        Restored modulus (E0).
    """
    return E0
