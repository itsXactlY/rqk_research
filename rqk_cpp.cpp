/**
 * Rational Quadratic Kernel (RQK) Implementation for Trading
 * ===========================================================
 * 
 * High-performance C++ implementation for real-time trading systems.
 * 
 * Mathematical Definition:
 *   K(x, y) = (1 + ||x - y||^2 / (2 * alpha * h^2))^(-alpha)
 * 
 * Parameters:
 *   - h (bandwidth): Controls smoothing window size
 *   - alpha (relative weighting): Controls shape and decay rate
 */

#include <vector>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <algorithm>
#include <iostream>
#include <iomanip>

namespace rqk {

/**
 * Rational Quadratic Kernel Calculator
 */
class RationalQuadraticKernel {
public:
    /**
     * @param h Bandwidth parameter (smoothing window)
     * @param alpha Relative weighting parameter (shape)
     * @param lookback Maximum number of historical bars to consider
     */
    RationalQuadraticKernel(double h = 8.0, double alpha = 5.0, int lookback = 100)
        : h_(h), alpha_(alpha), lookback_(lookback) {
        if (h <= 0) throw std::invalid_argument("Bandwidth h must be positive");
        if (alpha <= 0) throw std::invalid_argument("Alpha must be positive");
        if (lookback < 1) throw std::invalid_argument("Lookback must be >= 1");
    }

    /**
     * Calculate kernel weight for a given distance
     * @param dist_squared Squared distance from reference point
     * @return Kernel weight value
     */
    double weight(double dist_squared) const {
        return std::pow(1.0 + dist_squared / (2.0 * alpha_ * h_ * h_), -alpha_);
    }

    /**
     * Apply kernel smoothing to a price series
     * @param prices Vector of price data
     * @return Vector of smoothed prices
     */
    std::vector<double> smooth(const std::vector<double>& prices) const {
        std::vector<double> result(prices.size());
        
        for (size_t i = 0; i < prices.size(); ++i) {
            result[i] = smoothAt(prices, i);
        }
        
        return result;
    }

    /**
     * Calculate smoothed value at a specific index
     * Uses only historical data (non-causal filtering)
     */
    double smoothAt(const std::vector<double>& prices, size_t index) const {
        double weighted_sum = 0.0;
        double sum_weights = 0.0;
        
        int start = std::max(0, static_cast<int>(index) - lookback_ + 1);
        
        for (int j = start; j <= static_cast<int>(index); ++j) {
            double dist = static_cast<double>(index - j);
            double dist_squared = dist * dist;
            double w = weight(dist_squared);
            
            weighted_sum += w * prices[j];
            sum_weights += w;
        }
        
        return sum_weights > 0 ? weighted_sum / sum_weights : prices[index];
    }

    /**
     * Get current smoothed value (for real-time use)
     * @param recent_prices Most recent prices (newest last)
     * @return Current smoothed value
     */
    double currentValue(const std::vector<double>& recent_prices) const {
        if (recent_prices.empty()) {
            throw std::invalid_argument("Price vector cannot be empty");
        }
        return smoothAt(recent_prices, recent_prices.size() - 1);
    }

    // Getters
    double bandwidth() const { return h_; }
    double alpha() const { return alpha_; }
    int lookback() const { return lookback_; }

    // Setters
    void setBandwidth(double h) { 
        if (h <= 0) throw std::invalid_argument("Bandwidth must be positive");
        h_ = h; 
    }
    void setAlpha(double alpha) { 
        if (alpha <= 0) throw std::invalid_argument("Alpha must be positive");
        alpha_ = alpha; 
    }
    void setLookback(int lookback) { 
        if (lookback < 1) throw std::invalid_argument("Lookback must be >= 1");
        lookback_ = lookback; 
    }

private:
    double h_;        // Bandwidth parameter
    double alpha_;    // Relative weighting parameter
    int lookback_;    // Maximum lookback period
};

/**
 * Gaussian Kernel for comparison
 */
class GaussianKernel {
public:
    GaussianKernel(double h = 8.0, int lookback = 100)
        : h_(h), lookback_(lookback) {}

    double weight(double dist_squared) const {
        return std::exp(-dist_squared / (2.0 * h_ * h_));
    }

    std::vector<double> smooth(const std::vector<double>& prices) const {
        std::vector<double> result(prices.size());
        
        for (size_t i = 0; i < prices.size(); ++i) {
            double weighted_sum = 0.0;
            double sum_weights = 0.0;
            
            int start = std::max(0, static_cast<int>(i) - lookback_ + 1);
            
            for (int j = start; j <= static_cast<int>(i); ++j) {
                double dist = static_cast<double>(i - j);
                double w = weight(dist * dist);
                weighted_sum += w * prices[j];
                sum_weights += w;
            }
            
            result[i] = sum_weights > 0 ? weighted_sum / sum_weights : prices[i];
        }
        
        return result;
    }

private:
    double h_;
    int lookback_;
};

/**
 * Exponential Moving Average for comparison
 */
class EMA {
public:
    EMA(int period = 20) : period_(period) {
        alpha_ = 2.0 / (period + 1.0);
    }

    std::vector<double> smooth(const std::vector<double>& prices) const {
        if (prices.empty()) return {};
        
        std::vector<double> result(prices.size());
        result[0] = prices[0];
        
        for (size_t i = 1; i < prices.size(); ++i) {
            result[i] = alpha_ * prices[i] + (1.0 - alpha_) * result[i - 1];
        }
        
        return result;
    }

private:
    int period_;
    double alpha_;
};

/**
 * Comparison metrics between smoothing methods
 */
struct SmoothingMetrics {
    double rmse;
    double max_error;
    double avg_error;
    double correlation;
};

SmoothingMetrics calculateMetrics(const std::vector<double>& original,
                                   const std::vector<double>& smoothed) {
    if (original.size() != smoothed.size() || original.empty()) {
        throw std::invalid_argument("Vectors must be same non-zero size");
    }

    SmoothingMetrics metrics;
    double sum_sq_error = 0.0;
    double max_err = 0.0;
    double sum_error = 0.0;
    
    double mean_orig = std::accumulate(original.begin(), original.end(), 0.0) / original.size();
    double mean_smooth = std::accumulate(smoothed.begin(), smoothed.end(), 0.0) / smoothed.size();
    
    double cov = 0.0, var_orig = 0.0, var_smooth = 0.0;
    
    for (size_t i = 0; i < original.size(); ++i) {
        double error = original[i] - smoothed[i];
        sum_sq_error += error * error;
        max_err = std::max(max_err, std::abs(error));
        sum_error += error;
        
        cov += (original[i] - mean_orig) * (smoothed[i] - mean_smooth);
        var_orig += (original[i] - mean_orig) * (original[i] - mean_orig);
        var_smooth += (smoothed[i] - mean_smooth) * (smoothed[i] - mean_smooth);
    }
    
    metrics.rmse = std::sqrt(sum_sq_error / original.size());
    metrics.max_error = max_err;
    metrics.avg_error = sum_error / original.size();
    
    double denom = std::sqrt(var_orig * var_smooth);
    metrics.correlation = denom > 0 ? cov / denom : 0.0;
    
    return metrics;
}

} // namespace rqk


// ============== EXAMPLE USAGE ==============
int main() {
    std::cout << "Rational Quadratic Kernel Trading Implementation\n";
    std::cout << "==============================================\n\n";

    // Generate synthetic price data
    std::vector<double> prices;
    const int n = 500;
    
    for (int i = 0; i < n; ++i) {
        double trend = 100.0 + 50.0 * i / n;
        double cycle = 10.0 * std::sin(8.0 * M_PI * i / n);
        double noise = 3.0 * (static_cast<double>(rand()) / RAND_MAX - 0.5);
        prices.push_back(trend + cycle + noise);
    }

    // Create kernels with different parameters
    rqk::RationalQuadraticKernel rqk_default(8.0, 5.0, 100);
    rqk::RationalQuadraticKernel rqk_high_alpha(8.0, 50.0, 100);
    rqk::RationalQuadraticKernel rqk_low_alpha(8.0, 1.0, 100);
    rqk::GaussianKernel gaussian(8.0, 100);
    rqk::EMA ema(16);

    // Apply smoothing
    auto rqk_smooth = rqk_default.smooth(prices);
    auto rqk_high = rqk_high_alpha.smooth(prices);
    auto rqk_low = rqk_low_alpha.smooth(prices);
    auto gauss_smooth = gaussian.smooth(prices);
    auto ema_smooth = ema.smooth(prices);

    // Calculate and display metrics
    std::cout << "Smoothing Method Comparison (h=8.0):\n";
    std::cout << std::string(60, '-') << "\n";
    std::cout << std::left << std::setw(25) << "Method" 
              << std::setw(12) << "RMSE" 
              << std::setw(12) << "Max Error" 
              << std::setw(12) << "Correlation" << "\n";
    std::cout << std::string(60, '-') << "\n";

    auto print_metrics = [&](const std::string& name, const std::vector<double>& smoothed) {
        auto m = rqk::calculateMetrics(prices, smoothed);
        std::cout << std::left << std::setw(25) << name
                  << std::setw(12) << std::fixed << std::setprecision(4) << m.rmse
                  << std::setw(12) << m.max_error
                  << std::setw(12) << m.correlation << "\n";
    };

    print_metrics("RQK (α=5.0, h=8.0)", rqk_smooth);
    print_metrics("RQK (α=50.0, h=8.0)", rqk_high);
    print_metrics("RQK (α=1.0, h=8.0)", rqk_low);
    print_metrics("Gaussian (h=8.0)", gauss_smooth);
    print_metrics("EMA (period=16)", ema_smooth);

    std::cout << "\nWeight Distribution Analysis:\n";
    std::cout << std::string(60, '-') << "\n";
    
    // Show weight decay for different alpha values
    std::cout << "Bars Ago | α=1.0    | α=5.0    | α=50.0   | Gaussian\n";
    std::cout << std::string(60, '-') << "\n";
    
    for (int i = 0; i <= 20; i += 5) {
        double dist_sq = static_cast<double>(i * i);
        double w1 = rqk_low_alpha.weight(dist_sq);
        double w5 = rqk_default.weight(dist_sq);
        double w50 = rqk_high_alpha.weight(dist_sq);
        double wg = gaussian.weight(dist_sq);
        
        std::cout << std::setw(8) << i << " | "
                  << std::setw(8) << std::setprecision(4) << w1 << " | "
                  << std::setw(8) << w5 << " | "
                  << std::setw(8) << w50 << " | "
                  << std::setw(8) << wg << "\n";
    }

    std::cout << "\nUsage Example:\n";
    std::cout << "--------------\n";
    std::cout << "rqk::RationalQuadraticKernel filter(8.0, 5.0, 100);\n";
    std::cout << "// For each new price:\n";
    std::cout << "double smoothed = filter.currentValue(price_history);\n";

    return 0;
}
