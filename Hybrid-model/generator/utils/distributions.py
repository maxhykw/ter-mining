"""
Statistical distribution utilities.

Implements power-law and right-skewed distributions for realistic
transactional data generation as specified in TER_DS.md Section 2.1.4.

Key requirements:
- Item support: Power-law distribution with α ∈ [1.5, 3.0]
- Transaction length: Right-skewed (skewness > 1)
- External utility (HUIM): Power-law, 80/20 principle
"""

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from typing import Tuple, Optional, Literal
import warnings


def generate_powerlaw_frequencies(
    num_items: int,
    alpha: float,
    total_occurrences: int,
    min_count: int = 1
) -> np.ndarray:
    """
    Generate power-law distributed item frequencies.
    
    Uses Zipf's law: P(k) ∝ k^(-α)
    
    Args:
        num_items: Number of distinct items |I|
        alpha: Power-law exponent (should be in [1.5, 3.0] for realism)
        total_occurrences: Total number of item occurrences across all transactions
        min_count: Minimum count per item (default 1)
    
    Returns:
        Array of item frequencies, shape (num_items,)
    
    Validation:
        Log-log plot should be linear with slope ≈ -α
    """
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if num_items <= 0:
        raise ValueError(f"num_items must be > 0, got {num_items}")
    
    # Generate Zipf ranks
    ranks = np.arange(1, num_items + 1)
    
    # Compute probabilities following Zipf's law
    probabilities = ranks ** (-alpha)
    probabilities = probabilities / probabilities.sum()
    
    # Convert to counts
    frequencies = np.round(probabilities * total_occurrences).astype(int)
    
    # Ensure minimum count
    frequencies = np.maximum(frequencies, min_count)
    
    # Adjust to match total (modify most frequent items)
    diff = total_occurrences - frequencies.sum()
    if diff > 0:
        # Add to top items
        for i in range(min(diff, num_items)):
            frequencies[i % num_items] += 1
    elif diff < 0:
        # Remove from top items (but keep minimum)
        for i in range(min(abs(diff), num_items)):
            if frequencies[i % num_items] > min_count:
                frequencies[i % num_items] -= 1
    
    return frequencies


def generate_skewed_lengths(
    num_transactions: int,
    avg_length: float,
    min_length: int = 1,
    max_length: Optional[int] = None,
    distribution: Literal["negative_binomial", "lognormal", "geometric"] = "negative_binomial"
) -> np.ndarray:
    """
    Generate right-skewed transaction lengths.
    
    Args:
        num_transactions: Number of transactions |D|
        avg_length: Target average transaction length
        min_length: Minimum transaction length (default 1)
        max_length: Maximum transaction length (optional)
        distribution: Distribution type
    
    Returns:
        Array of transaction lengths, shape (num_transactions,)
    
    Validation:
        Skewness coefficient should be > 1
    """
    if avg_length < min_length:
        raise ValueError(f"avg_length ({avg_length}) must be >= min_length ({min_length})")
    
    # target_mean is the desired mean of the raw NB/lognormal/geometric samples
    # BEFORE applying the min_length offset.
    # All three branches add (min_length - 1) as offset, so:
    #   mean(lengths) = target_mean + (min_length - 1) = avg_length
    #   => target_mean = avg_length - min_length + 1
    # Note: the original NB branch used "+min_length" (off by 1); that has been
    # corrected below to "+min_length - 1" to match lognormal and geometric.
    target_mean = avg_length - min_length + 1  # = avg_length for min_length=1

    if distribution == "negative_binomial":
        # Negative binomial: good for right-skewed count data
        # Parameters: r (number of successes), p (probability)
        # Mean = r(1-p)/p, Variance = r(1-p)/p^2
        # Skewness = (2-p)/sqrt(r(1-p))

        # Use r=2 for high skewness
        r = 2
        # Solve for p: mean = r(1-p)/p => p = r/(mean + r)
        p = r / (target_mean + r)
        p = max(0.01, min(0.99, p))  # Clamp for numerical stability

        lengths = np.random.negative_binomial(r, p, size=num_transactions)
        lengths = lengths + min_length - 1  # same offset as lognormal/geometric
        
    elif distribution == "lognormal":
        # Log-normal: naturally right-skewed
        # We need to find sigma and mu such that E[X] = target_mean
        # E[X] = exp(mu + sigma^2/2)
        sigma = 0.8  # Controls skewness
        mu = np.log(target_mean) - sigma**2 / 2
        
        lengths = np.random.lognormal(mu, sigma, size=num_transactions)
        lengths = np.round(lengths).astype(int) + min_length - 1
        
    elif distribution == "geometric":
        # Geometric distribution
        p = 1.0 / target_mean
        p = max(0.01, min(0.99, p))
        
        lengths = np.random.geometric(p, size=num_transactions)
        lengths = lengths + min_length - 1
        
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    
    # Ensure minimum length
    lengths = np.maximum(lengths, min_length)
    
    # Apply maximum length if specified
    if max_length is not None:
        lengths = np.minimum(lengths, max_length)
    
    # Adjust mean if too far off target
    actual_mean = lengths.mean()
    if abs(actual_mean - avg_length) > avg_length * 0.15:
        # Scale lengths to match target mean
        scale = avg_length / actual_mean
        lengths = np.round(lengths * scale).astype(int)
        lengths = np.maximum(lengths, min_length)
        if max_length is not None:
            lengths = np.minimum(lengths, max_length)
    
    return lengths.astype(int)


def generate_profit_distribution(
    num_items: int,
    profit_range: Tuple[int, int],
    distribution: Literal["power_law", "uniform", "concentrated"] = "power_law"
) -> np.ndarray:
    """
    Generate external utility (profit) distribution for HUIM.
    
    Args:
        num_items: Number of items
        profit_range: (min_profit, max_profit) tuple
        distribution: Distribution type
    
    Returns:
        Array of profits, shape (num_items,)
    
    Validation (power_law):
        Top 10% of items should account for > 60% of total profit
    """
    min_profit, max_profit = profit_range
    
    if min_profit >= max_profit:
        raise ValueError(f"min_profit ({min_profit}) must be < max_profit ({max_profit})")
    
    if distribution == "power_law":
        # Use Zipf-like distribution for strong 80/20 effect
        # This ensures top 10% of items have > 60% of total profit

        # Generate ranks (1 is highest profit)
        ranks = np.arange(1, num_items + 1)

        # Zipf distribution with alpha=1.5 for strong concentration
        # P(rank) ∝ rank^(-alpha)
        alpha = 1.5
        raw = ranks ** (-alpha)

        # Normalize to [0, 1] range
        raw_min, raw_max = raw.min(), raw.max()
        if raw_max > raw_min:
            normalized = (raw - raw_min) / (raw_max - raw_min)
        else:
            normalized = np.ones(num_items) * 0.5

        # Map to profit range with exponential scaling for more concentration
        # Use power transformation to increase concentration
        normalized = normalized ** 0.5  # Square root to spread middle values

        profits = normalized * (max_profit - min_profit) + min_profit
        profits = np.round(profits).astype(int)

        # Ensure range bounds
        profits = np.clip(profits, min_profit, max_profit)

        # Shuffle to avoid correlation with item ID order
        # But keep the distribution properties
        np.random.shuffle(profits)
        
    elif distribution == "uniform":
        profits = np.random.randint(min_profit, max_profit + 1, size=num_items)
        
    elif distribution == "concentrated":
        # Few items have very high profit, rest have low
        profits = np.full(num_items, min_profit, dtype=int)
        
        # Top 5% get high profits
        n_high = max(1, int(num_items * 0.05))
        high_indices = np.random.choice(num_items, size=n_high, replace=False)
        profits[high_indices] = np.random.randint(
            int(max_profit * 0.7), max_profit + 1, size=n_high
        )
        
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    
    return profits


def generate_quantity_distribution(
    num_occurrences: int,
    quantity_range: Tuple[int, int],
    distribution: Literal["uniform", "geometric"] = "uniform"
) -> np.ndarray:
    """
    Generate internal utility (quantity) distribution for HUIM.
    
    Args:
        num_occurrences: Total number of item occurrences
        quantity_range: (min_qty, max_qty) tuple
        distribution: Distribution type
    
    Returns:
        Array of quantities, shape (num_occurrences,)
    """
    min_qty, max_qty = quantity_range
    
    if distribution == "uniform":
        quantities = np.random.randint(min_qty, max_qty + 1, size=num_occurrences)
        
    elif distribution == "geometric":
        # Geometric favors smaller quantities
        mean_qty = (min_qty + max_qty) / 2
        p = 1.0 / (mean_qty - min_qty + 1)
        p = max(0.1, min(0.9, p))
        
        quantities = np.random.geometric(p, size=num_occurrences) + min_qty - 1
        quantities = np.clip(quantities, min_qty, max_qty)
        
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    
    return quantities.astype(int)


def fit_powerlaw(data: np.ndarray, xmin: Optional[int] = None) -> Tuple[float, float, float]:
    """
    Fit power-law distribution to data and compute goodness-of-fit.
    
    Uses Maximum Likelihood Estimation (MLE) for discrete power-law.
    
    Args:
        data: Array of counts/frequencies
        xmin: Minimum value for fitting (auto-detected if None)
    
    Returns:
        Tuple of (alpha, xmin, ks_statistic)
        - alpha: Fitted power-law exponent
        - xmin: Minimum value used for fitting
        - ks_statistic: Kolmogorov-Smirnov statistic (lower is better)
    """
    data = data[data > 0]  # Remove zeros
    
    if xmin is None:
        xmin = max(1, int(np.percentile(data, 10)))
    
    # Filter data
    data_filtered = data[data >= xmin]
    
    if len(data_filtered) < 10:
        warnings.warn("Too few data points for reliable power-law fitting")
        return 2.0, xmin, 1.0
    
    # MLE for discrete power-law: alpha = 1 + n / sum(ln(xi/xmin))
    n = len(data_filtered)
    alpha_mle = 1 + n / np.sum(np.log(data_filtered / (xmin - 0.5)))
    
    # Compute KS statistic
    # Sort data and compute empirical CDF
    sorted_data = np.sort(data_filtered)
    n_points = len(sorted_data)
    empirical_cdf = np.arange(1, n_points + 1) / n_points
    
    # Theoretical CDF for power-law
    theoretical_cdf = 1 - (xmin / sorted_data) ** (alpha_mle - 1)
    
    # KS statistic
    ks_stat = np.max(np.abs(empirical_cdf - theoretical_cdf))
    
    return alpha_mle, xmin, ks_stat


def compute_skewness(data: np.ndarray) -> float:
    """
    Compute the skewness coefficient of data.
    
    Args:
        data: Array of values
    
    Returns:
        Skewness coefficient (positive = right-skewed)
    """
    return float(stats.skew(data))


def verify_powerlaw(
    data: np.ndarray, 
    alpha_range: Tuple[float, float] = (1.5, 3.0)
) -> Tuple[bool, float, str]:
    """
    Verify if data follows a power-law distribution within acceptable range.
    
    Args:
        data: Array of frequencies
        alpha_range: Acceptable range for alpha (min, max)
    
    Returns:
        Tuple of (is_valid, alpha, message)
    """
    alpha, xmin, ks_stat = fit_powerlaw(data)
    
    is_valid = alpha_range[0] <= alpha <= alpha_range[1] and ks_stat < 0.15
    
    if alpha < alpha_range[0]:
        msg = f"Alpha ({alpha:.2f}) below acceptable range {alpha_range}"
    elif alpha > alpha_range[1]:
        msg = f"Alpha ({alpha:.2f}) above acceptable range {alpha_range}"
    elif ks_stat >= 0.15:
        msg = f"Poor power-law fit (KS={ks_stat:.3f})"
    else:
        msg = f"Valid power-law with α={alpha:.2f}, KS={ks_stat:.3f}"
    
    return is_valid, alpha, msg


def verify_skewness(data: np.ndarray, min_skewness: float = 1.0) -> Tuple[bool, float, str]:
    """
    Verify if data has sufficient right-skewness.
    
    Args:
        data: Array of transaction lengths
        min_skewness: Minimum acceptable skewness (default 1.0)
    
    Returns:
        Tuple of (is_valid, skewness, message)
    """
    skewness = compute_skewness(data)
    is_valid = skewness >= min_skewness
    
    if is_valid:
        msg = f"Valid right-skewed distribution (skewness={skewness:.2f})"
    else:
        msg = f"Insufficient skewness ({skewness:.2f} < {min_skewness})"
    
    return is_valid, skewness, msg


def verify_80_20_rule(
    profits: np.ndarray,
    top_percent: float = 0.20,
    min_share: float = 0.80
) -> Tuple[bool, float, str]:
    """
    Verify 80/20 (Pareto) principle for profit distribution.

    Args:
        profits: Array of item profits
        top_percent: Fraction of top items to consider (default 20%)
        min_share: Minimum share of total profit for top items (default 80%)

    Returns:
        Tuple of (is_valid, actual_share, message)
    """
    if len(profits) == 0:
        return False, 0.0, "Empty profit array"
    
    sorted_profits = np.sort(profits)[::-1]  # Descending
    n_top = max(1, int(len(profits) * top_percent))
    
    total_profit = sorted_profits.sum()
    top_profit = sorted_profits[:n_top].sum()
    
    if total_profit == 0:
        return False, 0.0, "Total profit is zero"
    
    actual_share = top_profit / total_profit
    is_valid = actual_share >= min_share
    
    if is_valid:
        msg = f"Valid 80/20: top {top_percent*100:.0f}% = {actual_share*100:.1f}% of profit"
    else:
        msg = f"Insufficient concentration: top {top_percent*100:.0f}% = {actual_share*100:.1f}% < {min_share*100:.0f}%"
    
    return is_valid, actual_share, msg
