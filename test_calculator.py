#!/usr/bin/env python3
"""
Test script for Option Calculator validation.
Compares calculated values against known benchmarks.
"""

import json
import subprocess
import tempfile
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from pricing.european import EuropeanPricer
from pricing.american import AmericanPricer
from pricing.asian import AsianPricer
from pricing.binary import BinaryPricer


def test_european_black_scholes():
    """Test European option pricing against known Black-Scholes values."""
    print("\n" + "="*60)
    print("Testing European Options (Black-Scholes)")
    print("="*60)
    
    test_cases = [
        # (S, K, T, r, sigma, q, type, expected_price, tolerance)
        (100, 100, 1.0, 0.05, 0.20, 0.0, 'call', 10.451, 0.01),
        (100, 100, 1.0, 0.05, 0.20, 0.0, 'put', 5.574, 0.01),
        (100, 110, 0.5, 0.05, 0.25, 0.0, 'call', 4.226, 0.01),
        (100, 110, 0.5, 0.05, 0.25, 0.0, 'put', 11.510, 0.01),
        (100, 90, 0.25, 0.05, 0.30, 0.02, 'call', 12.459, 0.01),
    ]
    
    passed = 0
    failed = 0
    
    for S, K, T, r, sigma, q, opt_type, expected, tol in test_cases:
        pricer = EuropeanPricer(S, K, T, r, sigma, q, opt_type)
        price = pricer.price()
        error = abs(price - expected)
        
        if error <= tol:
            status = "✓ PASS"
            passed += 1
        else:
            status = "✗ FAIL"
            failed += 1
        
        print(f"{opt_type.upper():4} S={S:3.0f} K={K:3.0f} T={T:4.2f} "
              f"σ={sigma:4.2f} | Price={price:7.3f} "
              f"(Expected={expected:7.3f}) {status}")
    
    print(f"\nResults: {passed} passed, {failed} failed")
    return failed == 0


def test_greeks():
    """Test Greeks calculation for European options."""
    print("\n" + "="*60)
    print("Testing Greeks Calculation")
    print("="*60)
    
    # ATM European call
    S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.20, 0.0
    pricer = EuropeanPricer(S, K, T, r, sigma, q, 'call')
    
    print(f"\nEuropean Call: S={S}, K={K}, T={T}, r={r}, σ={sigma}")
    print(f"Price:  {pricer.price():8.4f}")
    print(f"Delta:  {pricer.delta():8.4f}  (Should be ~0.5-0.7 for ATM call)")
    print(f"Gamma:  {pricer.gamma():8.4f}  (Should be positive)")
    print(f"Vega:   {pricer.vega():8.4f}  (Should be positive)")
    print(f"Theta:  {pricer.theta():8.4f}  (Should be negative)")
    print(f"Rho:    {pricer.rho():8.4f}  (Should be positive for call)")
    
    # Check Greeks bounds
    delta = pricer.delta()
    gamma = pricer.gamma()
    vega = pricer.vega()
    theta = pricer.theta()
    
    checks = [
        (0 <= delta <= 1, "Delta in range [0,1] for call"),
        (gamma > 0, "Gamma is positive"),
        (vega > 0, "Vega is positive"),
        (theta < 0, "Theta is negative (time decay)"),
    ]
    
    print("\nGreeks Validation:")
    all_valid = True
    for condition, description in checks:
        status = "✓" if condition else "✗"
        print(f"{status} {description}")
        all_valid = all_valid and condition
    
    return all_valid


def test_american_vs_european():
    """Test that American option value >= European option value."""
    print("\n" + "="*60)
    print("Testing American vs European Options")
    print("="*60)
    
    test_cases = [
        (100, 100, 1.0, 0.05, 0.20, 0.0, 'call'),
        (100, 100, 1.0, 0.05, 0.20, 0.0, 'put'),
        (100, 110, 0.5, 0.05, 0.25, 0.02, 'put'),
    ]
    
    all_valid = True
    
    for S, K, T, r, sigma, q, opt_type in test_cases:
        euro_pricer = EuropeanPricer(S, K, T, r, sigma, q, opt_type)
        amer_pricer = AmericanPricer(S, K, T, r, sigma, q, opt_type, steps=100)
        
        euro_price = euro_pricer.price()
        amer_price = amer_pricer.price()
        
        valid = amer_price >= euro_price - 1e-6  # Allow small numerical error
        status = "✓" if valid else "✗"
        
        print(f"{opt_type.upper():4} S={S:3.0f} K={K:3.0f} | "
              f"European={euro_price:7.3f} American={amer_price:7.3f} "
              f"Diff={amer_price-euro_price:6.3f} {status}")
        
        all_valid = all_valid and valid
    
    return all_valid


def test_monte_carlo_convergence():
    """Test Monte Carlo convergence for Asian options."""
    print("\n" + "="*60)
    print("Testing Monte Carlo Convergence (Asian Option)")
    print("="*60)
    
    S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.20, 0.0
    
    print(f"\nAsian Call: S={S}, K={K}, T={T}, r={r}, σ={sigma}")
    print("Arithmetic averaging, 252 time steps")
    
    simulations = [1000, 5000, 10000, 50000]
    prices = []
    errors = []
    
    for n_sims in simulations:
        pricer = AsianPricer(S, K, T, r, sigma, q, 'call',
                           n_simulations=n_sims, time_steps=252,
                           averaging_type='arithmetic', seed=42)
        price = pricer.price()
        se = pricer.standard_error()
        prices.append(price)
        errors.append(se)
        
        print(f"N={n_sims:6d}: Price={price:7.4f} SE={se:7.5f} "
              f"95% CI=[{price-1.96*se:7.4f}, {price+1.96*se:7.4f}]")
    
    # Check that standard error decreases
    converging = all(errors[i] > errors[i+1] for i in range(len(errors)-1))
    
    if converging:
        print("\n✓ Standard error decreases with more simulations")
    else:
        print("\n✗ Standard error not consistently decreasing")
    
    return converging


def test_binary_options():
    """Test binary option pricing."""
    print("\n" + "="*60)
    print("Testing Binary Options")
    print("="*60)
    
    import numpy as np  # Import numpy at the beginning
    
    S, K, T, r, sigma, q = 100, 105, 0.25, 0.05, 0.20, 0.0
    cash = 10.0
    
    # Cash-or-nothing call
    pricer = BinaryPricer(S, K, T, r, sigma, q, 'call',
                         'cash_or_nothing', cash)
    price = pricer.price()
    
    print(f"\nCash-or-Nothing Call:")
    print(f"S={S}, K={K}, T={T}, Cash={cash}")
    print(f"Price: {price:7.4f}")
    print(f"Max possible value: {cash * np.exp(-r*T):7.4f} (discounted cash)")
    
    # Should be between 0 and discounted cash amount
    max_value = cash * np.exp(-r * T)
    valid = 0 <= price <= max_value
    print(f"{'✓' if valid else '✗'} Price in valid range [0, {max_value:.2f}]")
    
    # Asset-or-nothing call
    pricer2 = BinaryPricer(S, K, T, r, sigma, q, 'call',
                          'asset_or_nothing')
    price2 = pricer2.price()
    
    print(f"\nAsset-or-Nothing Call:")
    print(f"Price: {price2:7.4f}")
    print(f"Max possible value: {S * np.exp(-q*T):7.4f} (discounted asset)")
    
    return valid


def test_full_pipeline():
    """Test the complete pipeline with config file."""
    print("\n" + "="*60)
    print("Testing Full Pipeline with Config Files")
    print("="*60)
    
    # Create temporary config file
    config = {
        "option_style": "european",
        "option_type": "call",
        "underlying_price": 100.0,
        "strike_price": 100.0,
        "time_to_expiry": 1.0,
        "risk_free_rate": 0.05,
        "volatility": 0.20,
        "dividend_yield": 0.0
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(config, f)
        config_file = f.name
    
    try:
        # Run the main program
        result = subprocess.run(
            [sys.executable, 'main.py', config_file],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        if result.returncode == 0:
            print("✓ Main program executed successfully")
            if "Theoretical Price" in result.stdout:
                print("✓ Price calculated and displayed")
            if "Delta" in result.stdout:
                print("✓ Greeks calculated and displayed")
            return True
        else:
            print("✗ Main program failed")
            print("Error:", result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print("✗ Program timed out")
        return False
    except Exception as e:
        print(f"✗ Error running program: {e}")
        return False
    finally:
        # Clean up temp file
        try:
            os.unlink(config_file)
        except:
            pass


def main():
    """Run all tests."""
    print("\n" + "#"*60)
    print("# OPTION CALCULATOR TEST SUITE")
    print("#"*60)
    
    tests = [
        ("European Black-Scholes", test_european_black_scholes),
        ("Greeks Calculation", test_greeks),
        ("American vs European", test_american_vs_european),
        ("Monte Carlo Convergence", test_monte_carlo_convergence),
        ("Binary Options", test_binary_options),
        ("Full Pipeline", test_full_pipeline),
    ]
    
    results = []
    
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n✗ Test '{name}' failed with error: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "#"*60)
    print("# TEST SUMMARY")
    print("#"*60)
    
    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:8} {name}")
    
    print(f"\nTotal: {passed_count}/{total_count} tests passed")
    
    if passed_count == total_count:
        print("\n🎉 All tests passed! The Option Calculator is working correctly.")
    else:
        print(f"\n⚠️  {total_count - passed_count} test(s) failed. Please review the implementation.")
    
    return passed_count == total_count


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
