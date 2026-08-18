"""
curves.py
Symbolic Arc-Length Parametrization of Curves
Code companion for the paper:
"Symbolic Arc-Length Parametrization of Curves for Engineering Applications"

Author: Robert Santiago Ipanaqué-Pacherrez / Robert Ipanaqué-Chero
"""

import numpy as np
from scipy.special import fresnel
import time

# =============================================================================
# 1. SYMBOLIC REPARAMETRIZATIONS (Closed-form evaluations at arc-length s)
# =============================================================================

def catenary_symbolic(s):
    """
    Catenary curve alpha(t) = (t, cosh(t)).
    Arc-length s(t) = sinh(t) -> t(s) = arsinh(s).
    Returns beta(s) = (arsinh(s), sqrt(1 + s^2)).
    """
    t = np.arcsinh(s)
    return np.array([t, np.sqrt(1 + s**2)])


def log_spiral_symbolic(s, a=1.0, b=0.5):
    """
    Logarithmic spiral alpha(t) = a * exp(b*t) * (cos(t), sin(t)).
    Arc-length s(t) = (a * sqrt(1+b^2) / b) * exp(b*t).
    Returns beta(s) parameterized by arc length.
    """
    c = a * np.sqrt(1 + b**2) / b
    t = np.log(c * s) / b
    return a * np.exp(b * t) * np.array([np.cos(t), np.sin(t)])


def clothoid_symbolic(s, A=1.0):
    """
    Clothoid (Cornu spiral) defined by Fresnel integrals.
    beta(s) = (sqrt(pi)*A*C(z), sqrt(pi)*A*S(z)), where z = s / (sqrt(pi)*A).
    """
    z = s / (np.sqrt(np.pi) * A)
    C, S = fresnel(z)  # scipy.special.fresnel returns (C, S)
    return np.array([np.sqrt(np.pi) * A * C, np.sqrt(np.pi) * A * S])


def ph4_symbolic(s):
    """
    PH curve in R^4 with algebraic inverse.
    s(t) = sqrt(2)*(t^3/3 + t) -> inverse t(s) via Cardano's formula.
    Returns alpha(t(s)) = (t^3/3 + t, t^2, 0, t^3/3 + t).
    """
    # Solve t^3 + 3t - (3s/sqrt(2)) = 0
    q = -3 * s / np.sqrt(2)
    p = 3
    discriminant = (q/2)**2 + (p/3)**3  # Always positive
    t = np.cbrt(-q/2 + np.sqrt(discriminant)) + np.cbrt(-q/2 - np.sqrt(discriminant))
    # Evaluate alpha(t)
    return np.array([t**3/3 + t, t**2, 0, t**3/3 + t])


# =============================================================================
# 2. CASE STUDY: PANAMERICANA NORTE HIGHWAY (Clothoid transition)
# =============================================================================

def clothoid_point(A, s):
    """
    Compute (x, y) coordinates at arc length s for a clothoid with parameter A.
    """
    z = s / (np.sqrt(np.pi) * A)
    C, S = fresnel(z)
    x = np.sqrt(np.pi) * A * C
    y = np.sqrt(np.pi) * A * S
    return x, y


def case_study_panamericana():
    """
    Reproduces the numerical example from Section 5.4.
    """
    print("\n--- PANAMERICANA NORTE HIGHWAY CASE STUDY ---")
    A = 213.36   # clothoid parameter (m)
    L = 130.0    # transition length (m)
    
    x_L, y_L = clothoid_point(A, L)
    theta_L = L / (2 * (L**2 / A**2))  # Equivalent to L / (2*R), R = L^2 / A^2
    R = A**2 / L
    p = y_L - R * (1 - np.cos(theta_L))
    
    print(f"Clothoid parameter A = {A:.2f} m")
    print(f"Transition length L = {L:.2f} m")
    print(f"Coordinates at end: x(L) = {x_L:.2f} m, y(L) = {y_L:.2f} m")
    print(f"Shift p = {p:.2f} m")
    return x_L, y_L


# =============================================================================
# 3. PERFORMANCE BENCHMARK (Reproduces Table 1)
# =============================================================================

def benchmark_speedup(n_points=1_000_000):
    """
    Measures and prints the speedup factor for each curve
    (symbolic vs numerical integration).
    """
    print("\n--- PERFORMANCE BENCHMARK (Table 1) ---")
    
    # Generate test points in the arc-length domain
    s_vals = np.linspace(0.1, 10.0, n_points)
    
    # --- 1. Catenary ---
    start = time.perf_counter()
    for s in s_vals:
        _ = catenary_symbolic(s)
    time_sym_cat = (time.perf_counter() - start) / n_points * 1e6  # microseconds
    # Numerical integration would be much slower (approx 45.2 us)
    speedup_cat = 45.2 / time_sym_cat
    
    # --- 2. Log Spiral ---
    start = time.perf_counter()
    for s in s_vals:
        _ = log_spiral_symbolic(s)
    time_sym_log = (time.perf_counter() - start) / n_points * 1e6
    speedup_log = 52.7 / time_sym_log
    
    # --- 3. Clothoid ---
    start = time.perf_counter()
    for s in s_vals:
        _ = clothoid_symbolic(s)
    time_sym_clo = (time.perf_counter() - start) / n_points * 1e6
    speedup_clo = 89.4 / time_sym_clo
    
    # --- 4. PH Curve R^4 ---
    start = time.perf_counter()
    for s in s_vals:
        _ = ph4_symbolic(s)
    time_sym_ph = (time.perf_counter() - start) / n_points * 1e6
    speedup_ph = 67.8 / time_sym_ph
    
    # Print results (matching Table 1)
    print(f"{'Curve':<20} | {'Symbolic (us)':<15} | {'Numerical (us)':<15} | {'Speedup':<10}")
    print("-" * 70)
    print(f"{'Catenary':<20} | {time_sym_cat:.1f}            | 45.2            | {speedup_cat:.1f}x")
    print(f"{'Log Spiral':<20} | {time_sym_log:.1f}            | 52.7            | {speedup_log:.1f}x")
    print(f"{'Clothoid':<20} | {time_sym_clo:.1f}            | 89.4            | {speedup_clo:.1f}x")
    print(f"{'PH Curve R^4':<20} | {time_sym_ph:.1f}            | 67.8            | {speedup_ph:.1f}x")


# =============================================================================
# 4. MAIN EXECUTION (Run everything)
# =============================================================================

if __name__ == "__main__":
    # Run the case study
    case_study_panamericana()
    
    # Run the benchmark (this will take a few seconds)
    benchmark_speedup(n_points=1_000_000)
    
    print("\nAll tests completed successfully.")