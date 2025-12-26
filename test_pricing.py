import numpy as np

from pricing.european_pricer import EuropeanPricer
from pricing.american_pricer import AmericanPricer
from pricing.asian_pricer import AsianPricer
from pricing.binary_pricer import BinaryPricer
from models.black_scholes import BlackScholesModel


def test_european_put_call_parity():
    S, K, r, q, sigma, T = 100, 100, 0.02, 0.01, 0.20, 1.0

    call_price = EuropeanPricer(S, K, r, q, sigma, T, "call").price()
    put_price  = EuropeanPricer(S, K, r, q, sigma, T, "put").price()

    lhs = call_price - put_price
    rhs = S * np.exp(-q * T) - K * np.exp(-r * T)

    assert abs(lhs - rhs) < 1e-8


def test_american_vs_european_no_dividend_call():
    # American call should equal European call if q = 0
    S, K, r, q, sigma, T = 100, 100, 0.02, 0.0, 0.20, 1.0

    call_euro = EuropeanPricer(S, K, r, q, sigma, T, "call").price()
    call_am   = AmericanPricer(S, K, r, q, sigma, T, "call").price()

    assert abs(call_euro - call_am) < 1e-8


def test_american_put_ge_european_put():
    S, K, r, q, sigma, T = 100, 100, 0.02, 0.01, 0.20, 1.0

    put_euro = EuropeanPricer(S, K, r, q, sigma, T, "put").price()
    put_am   = AmericanPricer(S, K, r, q, sigma, T, "put").price()

    assert put_am >= put_euro


def test_asian_1step_vs_european():
    # If 1 step → average is basically ST, so Asian ≈ European
    S, K, r, q, sigma, T = 100, 100, 0.02, 0.01, 0.20, 1.0

    euro_call = EuropeanPricer(S, K, r, q, sigma, T, "call").price()
    asian_call = AsianPricer(
        S, K, r, q, sigma, T, 
        "call", averaging_type="arithmetic", time_steps=1, num_paths=20000
    ).price()

    assert abs(asian_call - euro_call) / euro_call < 0.05  # within 5%


def test_binary_closed_form_vs_mc_cash_call():
    S, K, r, q, sigma, T = 100, 100, 0.01, 0.00, 0.20, 1.0

    pricer = BinaryPricer(
        S, K, r, q, sigma, T, 
        option_type="call", 
        binary_type="cash_or_nothing",
        cash_amount=10
    )

    closed = pricer.price()
    mc = pricer._price_monte_carlo(num_paths=30000)

    assert abs(closed - mc) / closed < 0.05


def test_binary_closed_form_vs_mc_asset_put():
    S, K, r, q, sigma, T = 100, 100, 0.01, 0.00, 0.20, 1.0

    pricer = BinaryPricer(
        S, K, r, q, sigma, T,
        option_type="put",
        binary_type="asset_or_nothing"
    )

    closed = pricer.price()
    mc = pricer._price_monte_carlo(num_paths=30000)

    assert abs(closed - mc) / closed < 0.05
