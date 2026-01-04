import pandas as pd
import numpy as np
import math
from scipy.stats import chisquare
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

class BenfordAnalyzer:
    def __init__(self, digit_position=1):
        """
        Initializes the BenfordAnalyzer.
        :param digit_position: The position of the digit to analyze (e.g., 1 for first digit).
        """
        if digit_position!= 1:
            raise NotImplementedError("Currently only first digit analysis is supported.")
        self.digit_position = digit_position
        self.benford_probabilities = self._calculate_benford_probs()
        self.results = {}
        self.observed_digits = None

    def _calculate_benford_probs(self):
        # Calculates the expected probabilities for first digits 1-9 according to Benford's Law.
        return {d: math.log10(1 + 1/d) for d in range(1, 10)}

    def _extract_first_digit(self, number):
        # Extracts the first significant (non-zero) digit from a number.
        if not isinstance(number, (int, float)):
            return None
        abs_num = abs(number)
        if abs_num == 0:
            return None # Benford's Law applies to non-zero numbers
        
        s = str(abs_num)
        for char in s:
            if char.isdigit() and char!= '0':
                return int(char)
        return None # Should not happen for valid numbers

    def preprocess_and_extract_digits(self, data_series):
        # Applies preprocessing (removes non-positive, extracts first digit).
        numeric_data = pd.to_numeric(data_series, errors='coerce').dropna()
        positive_data = numeric_data[numeric_data > 0]
        
        first_digits = positive_data.apply(self._extract_first_digit).dropna().astype(int)
        return first_digits

    def fit(self, data_series):
        # Analyzes the given data series for Benford's Law conformity.
        self.observed_digits = self.preprocess_and_extract_digits(data_series)
        
        if self.observed_digits.empty:
            print("Warning: No valid positive numbers found for analysis.")
            self.results = {} # Reset results if no valid data
            return self.results
            
        observed_counts = Counter(self.observed_digits)
        total_count = sum(observed_counts.values())
        
        observed_percentages = {d: (observed_counts.get(d, 0) / total_count) for d in range(1, 10)}
        
        # Prepare data for statistical tests
        observed_freqs_list = [observed_counts.get(d, 0) for d in range(1, 10)]
        expected_probs_list = [self.benford_probabilities[d] for d in range(1, 10)]
        expected_freqs_list = [p * total_count for p in expected_probs_list]
        
        """
        Chi-square test
        
        Filter out categories with zero expected frequencies to avoid errors in chisquare. For Benford's Law, expected frequencies for digits 1-9 are never zero, but for very small total_count, p * total_count might round to zero. This ensures chisquare doesn't fail.
        """
        valid_indices = [i for i, exp_f in enumerate(expected_freqs_list) if exp_f > 0]
        
        # Ensure observed_freqs_list also only contains valid indices
        filtered_observed_freqs = [observed_freqs_list[i] for i in valid_indices]
        filtered_expected_freqs = [expected_freqs_list[i] for i in valid_indices]

        # Only perform chi-square if there are valid frequencies
        if sum(filtered_expected_freqs) > 0:
            chi2_stat, p_chi2 = chisquare(f_obs=filtered_observed_freqs, 
                                          f_exp=filtered_expected_freqs)
        else:
            chi2_stat, p_chi2 = np.nan, np.nan # No valid data for chi-square

        # Mean Absolute Deviation (MAD)
        mad_value = sum(abs(observed_percentages[d] - self.benford_probabilities[d]) for d in range(1, 10)) / 9
        
        # Kolmogorov-Smirnov test (conceptual for discrete digit distribution)
        # A proper K-S test for discrete distributions against a theoretical CDF is more involved.
        # For this report, we indicate its conceptual application, and not its practical application.
        ks_stat = "N/A (Conceptual for discrete digit distribution)"
        p_ks = "N/A (Conceptual for discrete digit distribution)"

        self.results = {
            "observed_percentages": observed_percentages,
            "benford_probabilities": self.benford_probabilities,
            "chi2_stat": chi2_stat,
            "p_chi2": p_chi2,
            "mad_value": mad_value,
            "ks_stat": ks_stat,
            "p_ks": p_ks,
            "total_observations": total_count
        }
        return self.results

    def plot_distribution(self, title="Leading Digit Distribution"):
        # Plots the observed vs. Benford's Law distributions.
        if not self.results:
            print("Please run.fit() first to generate results.")
            return

        digits = list(range(1, 10))
        observed_pct = [self.results["observed_percentages"].get(d, 0) * 100 for d in digits]
        benford_pct = [self.results["benford_probabilities"].get(d, 0) * 100 for d in digits]

        fig, ax = plt.subplots(figsize=(10, 6))
        
        bar_width = 0.35
        index = np.arange(len(digits))

        rects1 = ax.bar(index - bar_width/2, observed_pct, bar_width, label='Observed Frequency', color='skyblue', alpha=0.8)
        rects2 = ax.bar(index + bar_width/2, benford_pct, bar_width, label='Benford\'s Law Expected', color='orange', alpha=0.8)
        
        ax.set_xlabel("Leading Digit")
        ax.set_ylabel("Frequency (%)")
        ax.set_title(title)
        ax.set_xticks(index)
        ax.set_xticklabels(digits)
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def generate_normal_data(size, mean_log=8.0, std_log=1.5, scale_factor=100):
        """
        Generates Benford-compliant data using a log-normal distribution.
        :param size: Number of data points.
        :param mean_log: Mean of the underlying normal distribution for log(data).
        :param std_log: Standard deviation of the underlying normal distribution for log(data).
        :param scale_factor: Multiplier to adjust the magnitude of generated numbers.
        """
        # Log-normal distribution naturally follows Benford's Law
        data = np.random.lognormal(mean=mean_log, sigma=std_log, size=size) * scale_factor
        return pd.Series(data)

    @staticmethod
    def generate_fraudulent_data(size, min_val=100, max_val=100000, uniform_bias=False, target_digit_bias=None, bias_strength=0.5):
        """
        Generates fraudulent data that deviates from Benford's Law.
        Can be uniformly distributed or biased towards a specific leading digit.
        :param size: Number of data points.
        :param min_val: Minimum value for uniform distribution.
        :param max_val: Maximum value for uniform distribution.
        :param uniform_bias: If True, data is uniformly distributed (violates Benford).
        :param target_digit_bias: If an integer (1-9), biases numbers to start with this digit.
        :param bias_strength: How strongly to apply the bias (0.0 to 1.0).
        """
        generated_data = []
        if uniform_bias:
            generated_data = np.random.uniform(low=min_val, high=max_val, size=size)
        elif target_digit_bias is not None and 1 <= target_digit_bias <= 9:
            # Determine the number of digits based on the maximum value in the range
            num_digits_max_val = len(str(int(max_val)))
            
            for _ in range(size):
                if np.random.rand() < bias_strength:
                    # Generate a number starting with the target digit within its order of magnitude
                    lower_bound_digit = target_digit_bias * (10**(num_digits_max_val - 1))
                    upper_bound_digit = (target_digit_bias + 1) * (10**(num_digits_max_val - 1)) - 1
                    
                    # Ensure the generated number stays within the overall min_val and max_val
                    effective_lower_bound = max(lower_bound_digit, min_val)
                    effective_upper_bound = min(upper_bound_digit, max_val)
                    
                    if effective_lower_bound > effective_upper_bound:
                        # Fallback to general uniform if the specific digit range is inverted or too narrow
                        generated_data.append(np.random.uniform(min_val, max_val))
                    else:
                        generated_data.append(np.random.uniform(effective_lower_bound, effective_upper_bound))
                else:
                    # Generate a random number without bias for the remaining proportion
                    generated_data.append(np.random.uniform(min_val, max_val))
            generated_data = np.array(generated_data) # Convert list to numpy array
        else:
            # Default to a simple uniform distribution if no specific bias is set
            generated_data = np.random.uniform(low=min_val, high=max_val, size=size)
            
        return pd.Series(generated_data)

# Main execution block for testing the BenfordAnalyzer with different data types:
if __name__ == "__main__":
    # Set a random seed for reproducibility of results
    np.random.seed(42) 

    analyzer = BenfordAnalyzer()

    # --- Test with Normal Data ---
    print("\n--- Analyzing Normal (Benford-Compliant) Data ---")
    normal_data = BenfordAnalyzer.generate_normal_data(size=100000, mean_log=8.0, std_log=1.5, scale_factor=100)
    normal_results = analyzer.fit(normal_data)
    if normal_results:
        print("Normal Data Results:")
        print(f"  Chi-square Statistic: {normal_results['chi2_stat']:.4f}")
        print(f"  Chi-square p-value: {normal_results['p_chi2']:.4f}")
        print(f"  Mean Absolute Deviation (MAD): {normal_results['mad_value']:.4f}")
        analyzer.plot_distribution(title="Leading Digit Distribution - Normal Data")

    # --- Test with Fraudulent Data (Uniform Bias) ---
    print("\n--- Analyzing Fraudulent Data (Uniform Bias) ---")
    # Create a new analyzer instance for a fresh analysis context
    analyzer_fraud_uniform = BenfordAnalyzer() 
    fraud_uniform_data = BenfordAnalyzer.generate_fraudulent_data(size=100000, uniform_bias=True, min_val=100, max_val=999999)
    fraud_uniform_results = analyzer_fraud_uniform.fit(fraud_uniform_data)
    if fraud_uniform_results:
        print("Fraudulent Data (Uniform) Results:")
        print(f"  Chi-square Statistic: {fraud_uniform_results['chi2_stat']:.4f}")
        print(f"  Chi-square p-value: {fraud_uniform_results['p_chi2']:.4f}")
        print(f"  Mean Absolute Deviation (MAD): {fraud_uniform_results['mad_value']:.4f}")
        analyzer_fraud_uniform.plot_distribution(title="Leading Digit Distribution - Fraudulent (Uniform) Data")

    # --- Test with Fraudulent Data (Target Digit Bias - e.g., digit 9) ---
    print("\n--- Analyzing Fraudulent Data (Target Digit Bias - e.g., digit 9) ---")
    # Create another new analyzer instance
    analyzer_fraud_biased = BenfordAnalyzer() 
    fraud_biased_data = BenfordAnalyzer.generate_fraudulent_data(size=100000, target_digit_bias=9, bias_strength=0.6, min_val=100, max_val=999999)
    fraud_biased_results = analyzer_fraud_biased.fit(fraud_biased_data)
    if fraud_biased_results:
        print("Fraudulent Data (Biased) Results:")
        print(f"  Chi-square Statistic: {fraud_biased_results['chi2_stat']:.4f}")
        print(f"  Chi-square p-value: {fraud_biased_results['p_chi2']:.4f}")
        print(f"  Mean Absolute Deviation (MAD): {fraud_biased_results['mad_value']:.4f}")
        analyzer_fraud_biased.plot_distribution(title="Leading Digit Distribution - Fraudulent (Biased) Data (Digit 9)")
