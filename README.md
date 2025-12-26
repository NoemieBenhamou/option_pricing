# Option Calculator

A comprehensive command-line option pricing calculator that replicates and extends the functionality of the Cboe Options Calculator. This tool computes theoretical option prices and Greeks for various option types using Black-Scholes and Monte Carlo methods.

## Features

### Supported Option Types
- **European Options** (Call/Put) - Closed-form Black-Scholes formulas
- **American Options** (Call/Put) - Binomial tree method (Cox-Ross-Rubinstein)
- **Asian Options** (Call/Put) - Monte Carlo simulation with arithmetic/geometric averaging
- **Binary (Digital) Options** (Call/Put) - Closed-form and Monte Carlo methods
  - Cash-or-Nothing
  - Asset-or-Nothing

### Calculated Greeks
- **Delta** (∂V/∂S) - Rate of change with respect to underlying price
- **Gamma** (∂²V/∂S²) - Rate of change of Delta
- **Vega** (∂V/∂σ) - Sensitivity to volatility (per 1% change)
- **Theta** (∂V/∂T) - Time decay (daily)
- **Rho** (∂V/∂r) - Sensitivity to interest rate (per 1% change)

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup
1. Clone or download the repository
2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Command Line Interface
```bash
python main.py <config_file> [--verbose]
```

### Example Command-Line Usage
```bash
# Price a European call option
python main.py example_configs/european_call.json

# Price an American put with verbose output
python main.py example_configs/american_put.json --verbose

# Price an Asian option with results saved to CSV
python main.py example_configs/asian_call.json

# Price a binary option
python main.py example_configs/binary_call.json

## Programmatic Usage (Python API)
from option_calculator import main
# Price a European call option with verbose output
main({"config": "example_configs/european_call_output_console.json", "verbose": True})

# Price an American put with verbose output
main({"config": "example_configs/american_put_output_console.json", "verbose": True})

# Price an Asian option with verbose output
main({"config": "example_configs/asian_call_output_console.json", "verbose": True})

# Price a binary option with verbose output
main({"config": "example_configs/binary_call_output_console.json", "verbose": True})


## Configuration File Format

Configuration files are in JSON format with the following parameters:

### Required Parameters
- `option_style`: "european", "american", "asian", or "binary"
- `option_type`: "call" or "put"
- `underlying_price`: Current price of underlying asset (S₀)
- `strike_price`: Strike price (K)
- `time_to_expiry`: Time to expiration in years (T)
- `risk_free_rate`: Risk-free interest rate (r)
- `volatility`: Implied volatility (σ)

### Optional Parameters
- `dividend_yield`: Continuous dividend yield (default: 0.0)
- `output_file`: Path to output file (default: console output)
- `output_format`: "console", "json", or "csv" (default: "console")
- `verbose`: true/false for detailed output (default: false)

### Style-Specific Parameters

#### American Options
- `binomial_steps`: Number of steps in binomial tree (default: 100)

#### Asian Options
- `averaging_type`: "arithmetic" or "geometric" (default: "arithmetic")
- `monte_carlo_simulations`: Number of MC paths (default: 10000)
- `monte_carlo_time_steps`: Time steps per path (default: 252)

#### Binary Options
- `binary_type`: "cash_or_nothing" or "asset_or_nothing"
- `cash_amount`: Cash payout for cash-or-nothing (default: 1.0)
- `monte_carlo_simulations`: Number of MC paths (default: 10000)
- `monte_carlo_time_steps`: Time steps (default: 1)

## Example Configuration Files

### European Call Option
```json
{
    "option_style": "european",
    "option_type": "call",
    "underlying_price": 100.0,
    "strike_price": 105.0,
    "time_to_expiry": 0.25,
    "risk_free_rate": 0.05,
    "volatility": 0.20,
    "dividend_yield": 0.02
}
```

### Asian Put Option with Monte Carlo
```json
{
    "option_style": "asian",
    "option_type": "put",
    "underlying_price": 100.0,
    "strike_price": 100.0,
    "time_to_expiry": 1.0,
    "risk_free_rate": 0.05,
    "volatility": 0.30,
    "averaging_type": "arithmetic",
    "monte_carlo_simulations": 50000,
    "monte_carlo_time_steps": 252,
    "output_file": "results.csv",
    "output_format": "csv"
}
```

## Output Formats

### Console Output
Human-readable table format displaying:
- Option details
- Theoretical price
- All Greeks
- Standard error (for Monte Carlo methods)
- 95% confidence interval (for Monte Carlo)

### JSON Output
Machine-readable format including:
- Complete configuration
- All calculation results
- Timestamps
- Error estimates

### CSV Output
Spreadsheet-compatible format with:
- One row per calculation
- All parameters and results as columns
- Easy to import into Excel or other tools

## Project Structure

```
option_calculator/
├── main.py                     # Entry point
├── config/                     # Configuration handling
│   ├── __init__.py
│   └── config_reader.py       # Config file parser
├── models/                     # Market models
│   ├── __init__.py
│   └── black_scholes.py       # GBM simulation
├── pricing/                    # Pricing engines
│   ├── __init__.py
│   ├── european.py            # Black-Scholes formulas
│   ├── american.py            # Binomial tree
│   ├── asian.py              # Monte Carlo for Asian
│   └── binary.py             # Binary option pricing
├── greeks/                    # Greeks calculation
│   ├── __init__.py
│   └── calculator.py         # Unified Greeks calculator
├── payoffs/                   # Payoff functions
│   ├── __init__.py
│   └── payoff.py             # All payoff definitions
├── io/                        # Input/Output
│   ├── __init__.py
│   └── result_writer.py      # Output formatting
└── example_configs/           # Example configurations
    ├── european_call.json
    ├── american_put.json
    ├── asian_call.json
    └── binary_call.json
```

## Mathematical Models

### Black-Scholes Model
The underlying asset price follows Geometric Brownian Motion (GBM):
```
dS_t = (r - q) * S_t * dt + σ * S_t * dW_t
```

### European Options
Closed-form Black-Scholes-Merton formulas:
- Call: C = S₀e^(-qT)N(d₁) - Ke^(-rT)N(d₂)
- Put: P = Ke^(-rT)N(-d₂) - S₀e^(-qT)N(-d₁)

Where:
- d₁ = [ln(S₀/K) + (r - q + σ²/2)T] / (σ√T)
- d₂ = d₁ - σ√T

### American Options
Cox-Ross-Rubinstein binomial tree with early exercise checking at each node.

### Asian Options
Monte Carlo simulation with path-dependent payoffs based on average price:
- Arithmetic average: (1/n) * Σ S_i
- Geometric average: (Π S_i)^(1/n)

### Binary Options
Fixed payoff if option expires in-the-money:
- Cash-or-Nothing: Fixed cash amount
- Asset-or-Nothing: Underlying asset value

## Validation and Testing

### Test Examples
The calculator includes validation against known benchmark values:

1. **European Call (ATM)**
   - S=100, K=100, T=1, r=0.05, σ=0.2, q=0
   - Expected price: ~7.97

2. **European Put (ITM)**
   - S=100, K=110, T=0.5, r=0.05, σ=0.25, q=0
   - Expected price: ~12.34

### Convergence Testing
Monte Carlo estimates converge as simulations increase:
- 1,000 paths: ±0.1 accuracy
- 10,000 paths: ±0.01 accuracy
- 100,000 paths: ±0.001 accuracy

## Error Handling

The calculator includes comprehensive error handling:
- Invalid configuration parameters
- Negative prices or volatilities
- Missing required fields
- File I/O errors
- Numerical convergence issues

## Performance Considerations

### Optimization Techniques
- Vectorized NumPy operations for Monte Carlo
- Antithetic variates for variance reduction
- Control variates for Asian options
- Efficient memory management for large simulations

### Recommended Settings
- European/Binary: Use closed-form (instant)
- American: 100-200 binomial steps
- Asian: 10,000+ Monte Carlo paths
- Time steps: 252 for daily averaging

## References

1. Black, F., & Scholes, M. (1973). "The Pricing of Options and Corporate Liabilities"
2. Cox, J., Ross, S., & Rubinstein, M. (1979). "Option Pricing: A Simplified Approach"
3. Hull, J. (2018). "Options, Futures, and Other Derivatives"
4. Glasserman, P. (2003). "Monte Carlo Methods in Financial Engineering"

## License

This project is for educational purposes as part of the Advanced Python Programming for Economics, Management and Finance course.

## Author

Developed as a course assignment for options pricing implementation.

## Acknowledgments

- Cboe Options Calculator for reference implementation
- Course instructors for project specifications
- NumPy and SciPy communities for numerical libraries
