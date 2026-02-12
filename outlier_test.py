import numpy as np
from scipy import stats

def grubbs_test(data, alpha=0.05):
    """
    Performs Grubbs' test for a single outlier.
    Reference: Miller & Miller, Statistics and Chemometrics for Analytical Chemistry.
    """
    n = len(data)
    mean = np.mean(data)
    std_dev = np.std(data, ddof=1)
    g_calculated = max(abs(data - mean)) / std_dev
    
    # Critical value calculation
    t_dist = stats.t.ppf(1 - alpha / (2 * n), n - 2)
    g_critical = ((n - 1) / np.sqrt(n)) * np.sqrt(t_dist**2 / (n - 2 + t_dist**2))
    
    return g_calculated, g_critical, g_calculated > g_critical

def dixon_q_test(data, confidence=0.95):
    """
    Simplified Dixon's Q-test for small datasets (n=3 to 7).
    """
    sorted_data = np.sort(data)
    gap = abs(sorted_data[-1] - sorted_data[-2])
    range_val = abs(sorted_data[-1] - sorted_data[0])
    q_calc = gap / range_val
    return q_calc

if __name__ == "__main__":
    # Sample experimental data (e.g., Absorbance readings)
    data = np.array([0.402, 0.405, 0.408, 0.401, 0.499]) # 0.499 is a clear outlier candidate
    
    g_calc, g_crit, is_outlier = grubbs_test(data)
    print(f"--- Miller & Miller Chemometrics ---")
    print(f"Data: {data}")
    print(f"Grubbs Test: G_calc={g_calc:.4f}, G_crit={g_crit:.4f}")
    print(f"Outlier Detected: {is_outlier}")
