"""
Rational Quadratic Kernel (RQK) Implementation for Trading
===========================================================

The Rational Quadratic Kernel is defined as:
    K(x, y) = (1 + ||x - y||^2 / (2 * alpha * h^2))^(-alpha)

Parameters:
    - h (length/bandwidth): Controls smoothing window size
    - alpha (relative weighting): Controls shape and decay rate
        - alpha -> infinity approaches Gaussian kernel
        - alpha = 1 gives heavy tails (more weight to distant points)

Mathematical Properties:
    - Always positive definite
    - Combines benefits of Gaussian (smooth) and heavy-tailed kernels
    - More robust to outliers than Gaussian kernel
"""

import numpy as np
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt


def rational_quadratic_kernel(x: np.ndarray, y: float, h: float, alpha: float) -> np.ndarray:
    """
    Compute Rational Quadratic Kernel weights.
    
    Args:
        x: Array of historical values (or time indices)
        y: Current value (or time index) to compare against
        h: Bandwidth/length parameter
        alpha: Relative weighting parameter (shape parameter)
    
    Returns:
        Array of kernel weights
    """
    diff_squared = (x - y) ** 2
    return (1 + diff_squared / (2 * alpha * h ** 2)) ** (-alpha)


def rqk_smooth(prices: np.ndarray, h: float = 8.0, alpha: float = 5.0, 
               lookback: Optional[int] = None) -> np.ndarray:
    """
    Apply Rational Quadratic Kernel smoothing to price data.
    
    Args:
        prices: Array of price data
        h: Bandwidth parameter (default 8.0)
        alpha: Relative weighting parameter (default 5.0)
        lookback: Number of bars to look back (default: use all available history)
    
    Returns:
        Smoothed price array
    """
    n = len(prices)
    if lookback is None:
        lookback = min(n, int(h * 5))  # Default: 5x bandwidth
    
    smoothed = np.zeros(n)
    
    for i in range(n):
        # Get the lookback window
        start_idx = max(0, i - lookback + 1)
        window = prices[start_idx:i+1]
        
        if len(window) == 0:
            smoothed[i] = prices[i]
            continue
        
        # Time indices within the window (relative to current bar)
        time_indices = np.arange(len(window))
        current_time = len(window) - 1
        
        # Compute kernel weights
        weights = rational_quadratic_kernel(time_indices, current_time, h, alpha)
        
        # Normalize weights
        weights = weights / np.sum(weights)
        
        # Weighted average
        smoothed[i] = np.sum(window * weights)
    
    return smoothed


def gaussian_kernel(x: np.ndarray, y: float, h: float) -> np.ndarray:
    """Gaussian kernel for comparison."""
    diff_squared = (x - y) ** 2
    return np.exp(-diff_squared / (2 * h ** 2))


def gaussian_smooth(prices: np.ndarray, h: float = 8.0, 
                    lookback: Optional[int] = None) -> np.ndarray:
    """Apply Gaussian kernel smoothing."""
    n = len(prices)
    if lookback is None:
        lookback = min(n, int(h * 5))
    
    smoothed = np.zeros(n)
    
    for i in range(n):
        start_idx = max(0, i - lookback + 1)
        window = prices[start_idx:i+1]
        
        if len(window) == 0:
            smoothed[i] = prices[i]
            continue
        
        time_indices = np.arange(len(window))
        current_time = len(window) - 1
        
        weights = gaussian_kernel(time_indices, current_time, h)
        weights = weights / np.sum(weights)
        
        smoothed[i] = np.sum(window * weights)
    
    return smoothed


def ema(prices: np.ndarray, period: int = 20) -> np.ndarray:
    """Exponential Moving Average."""
    alpha = 2.0 / (period + 1)
    smoothed = np.zeros(len(prices))
    smoothed[0] = prices[0]
    
    for i in range(1, len(prices)):
        smoothed[i] = alpha * prices[i] + (1 - alpha) * smoothed[i-1]
    
    return smoothed


def sma(prices: np.ndarray, period: int = 20) -> np.ndarray:
    """Simple Moving Average."""
    return np.convolve(prices, np.ones(period)/period, mode='same')


def compare_kernels(prices: np.ndarray, h: float = 8.0, alpha: float = 5.0):
    """
    Compare different smoothing methods.
    """
    rqk_result = rqk_smooth(prices, h=h, alpha=alpha)
    gauss_result = gaussian_smooth(prices, h=h)
    ema_result = ema(prices, period=int(h*2))
    sma_result = sma(prices, period=int(h*2))
    
    return {
        'original': prices,
        'rqk': rqk_result,
        'gaussian': gauss_result,
        'ema': ema_result,
        'sma': sma_result
    }


def plot_comparison(results: dict, title: str = "Kernel Comparison"):
    """Plot comparison of different smoothing methods."""
    plt.figure(figsize=(14, 8))
    
    plt.plot(results['original'], label='Original', alpha=0.5, color='gray')
    plt.plot(results['rqk'], label=f'RQK (α={5.0}, h={8.0})', linewidth=2, color='blue')
    plt.plot(results['gaussian'], label='Gaussian', linewidth=2, color='red', linestyle='--')
    plt.plot(results['ema'], label='EMA', linewidth=2, color='green', linestyle='-.')
    plt.plot(results['sma'], label='SMA', linewidth=2, color='orange', linestyle=':')
    
    plt.title(title)
    plt.xlabel('Bar Index')
    plt.ylabel('Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('/home/alca/rqk_research/kernel_comparison.png', dpi=150)
    plt.close()


def analyze_weight_distributions():
    """Analyze how different alpha values affect weight distributions."""
    h = 8.0
    alphas = [0.5, 1.0, 2.0, 5.0, 10.0, 50.0]
    
    x = np.arange(50)
    y = 49  # Current bar at index 49
    
    plt.figure(figsize=(12, 6))
    
    for alpha in alphas:
        weights = rational_quadratic_kernel(x, y, h, alpha)
        weights = weights / np.sum(weights)
        plt.plot(x, weights, label=f'α={alpha}', linewidth=2)
    
    # Add Gaussian for comparison
    gauss_weights = gaussian_kernel(x, y, h)
    gauss_weights = gauss_weights / np.sum(gauss_weights)
    plt.plot(x, gauss_weights, label='Gaussian', linewidth=2, linestyle='--', color='black')
    
    plt.title('RQK Weight Distribution for Different α Values (h=8)')
    plt.xlabel('Bars Ago')
    plt.ylabel('Normalized Weight')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('/home/alca/rqk_research/weight_distributions.png', dpi=150)
    plt.close()


def generate_test_data(n: int = 500) -> np.ndarray:
    """Generate synthetic price data with trends and noise."""
    np.random.seed(42)
    
    # Base trend
    trend = np.linspace(100, 150, n)
    
    # Add cyclical component
    cycle = 10 * np.sin(np.linspace(0, 8*np.pi, n))
    
    # Add noise
    noise = np.random.normal(0, 3, n)
    
    # Combine
    prices = trend + cycle + noise
    
    return prices


if __name__ == "__main__":
    print("Rational Quadratic Kernel Research")
    print("=" * 50)
    
    # Generate test data
    prices = generate_test_data(500)
    
    # Compare methods
    results = compare_kernels(prices, h=8.0, alpha=5.0)
    
    # Calculate metrics
    print("\nSmoothing Method Comparison:")
    print("-" * 40)
    
    for method in ['rqk', 'gaussian', 'ema', 'sma']:
        residuals = prices - results[method]
        rmse = np.sqrt(np.mean(residuals**2))
        lag = np.argmax(np.correlate(prices - np.mean(prices), 
                                     results[method] - np.mean(results[method]), 
                                     mode='full')) - len(prices) + 1
        print(f"{method.upper():10s}: RMSE={rmse:.4f}, Estimated Lag={lag}")
    
    # Generate plots
    plot_comparison(results)
    analyze_weight_distributions()
    
    print("\nPlots saved to /home/alca/rqk_research/")
    print("- kernel_comparison.png")
    print("- weight_distributions.png")
