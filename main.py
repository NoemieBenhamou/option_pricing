#!/usr/bin/env python3
"""
Option Calculator - Main Entry Point
Replicates functionality of Cboe Options Calculator with additional exotic options.
"""

import sys
import argparse
import json
from pathlib import Path
from typing import Dict, Any

from config.config_reader import ConfigReader
from pricing.european import EuropeanPricer
from pricing.american import AmericanPricer
from pricing.asian import AsianPricer
from pricing.binary import BinaryPricer
from greeks.calculator import GreeksCalculator
from output_io.result_writer import ResultWriter


class OptionCalculator:
    """Main Option Calculator class that orchestrates pricing and Greeks computation."""
    
    def __init__(self, config_path: str):
        """Initialize the calculator with configuration file."""
        self.config = ConfigReader(config_path).read()
        self.validate_config()
        self.results = {}
        
    def validate_config(self):
        """Validate configuration parameters."""
        required_fields = ['underlying_price', 'strike_price', 'time_to_expiry', 
                          'risk_free_rate', 'volatility', 'option_type', 'option_style']
        
        for field in required_fields:
            if field not in self.config:
                raise ValueError(f"Missing required field: {field}")
        
        # Validate numeric parameters
        if self.config['underlying_price'] <= 0:
            raise ValueError("Underlying price must be positive")
        if self.config['strike_price'] <= 0:
            raise ValueError("Strike price must be positive")
        if self.config['time_to_expiry'] <= 0:
            raise ValueError("Time to expiry must be positive")
        if self.config['volatility'] <= 0:
            raise ValueError("Volatility must be positive")
        if self.config['risk_free_rate'] < 0:
            raise ValueError("Risk-free rate cannot be negative")
            
    def calculate(self):
        """Calculate option price and Greeks based on configuration."""
        option_style = self.config['option_style'].lower()
        option_type = self.config['option_type'].lower()
        
        # Extract common parameters
        S = self.config['underlying_price']
        K = self.config['strike_price']
        T = self.config['time_to_expiry']
        r = self.config['risk_free_rate']
        sigma = self.config['volatility']
        q = self.config.get('dividend_yield', 0.0)
        
        # Select appropriate pricer
        if option_style == 'european':
            pricer = EuropeanPricer(S, K, T, r, sigma, q, option_type)
        elif option_style == 'american':
            steps = self.config.get('binomial_steps', 100)
            pricer = AmericanPricer(S, K, T, r, sigma, q, option_type, steps)
        elif option_style == 'asian':
            n_simulations = self.config.get('monte_carlo_simulations', 10000)
            time_steps = self.config.get('monte_carlo_time_steps', 252)
            averaging_type = self.config.get('averaging_type', 'arithmetic')
            pricer = AsianPricer(S, K, T, r, sigma, q, option_type, 
                               n_simulations, time_steps, averaging_type)
        elif option_style == 'binary':
            n_simulations = self.config.get('monte_carlo_simulations', 10000)
            time_steps = self.config.get('monte_carlo_time_steps', 1)
            binary_type = self.config.get('binary_type', 'cash_or_nothing')
            cash_amount = self.config.get('cash_amount', 1.0)
            pricer = BinaryPricer(S, K, T, r, sigma, q, option_type, 
                                binary_type, cash_amount, n_simulations, time_steps)
        else:
            raise ValueError(f"Unsupported option style: {option_style}")
        
        # Calculate price
        price = pricer.price()
        self.results['price'] = price
        
        # Calculate standard error for Monte Carlo methods
        if hasattr(pricer, 'standard_error'):
            self.results['standard_error'] = pricer.standard_error()
        
        # Calculate Greeks
        greeks_calc = GreeksCalculator(pricer, self.config)
        greeks = greeks_calc.calculate_all()
        self.results.update(greeks)
        
        # Add configuration info to results
        self.results['option_style'] = option_style
        self.results['option_type'] = option_type
        self.results['underlying_price'] = S
        self.results['strike_price'] = K
        self.results['time_to_expiry'] = T
        self.results['risk_free_rate'] = r
        self.results['volatility'] = sigma
        self.results['dividend_yield'] = q
        
        return self.results
    
    def output_results(self):
        """Output results based on configuration."""
        writer = ResultWriter(self.config)
        writer.write(self.results)


def main(args=None):
    """Main function to run the Option Calculator.
     If args is provided (dict-like), argparse is skipped.
    """
    if args is None:
        parser = argparse.ArgumentParser(description='Option Calculator - Command Line Tool')
        parser.add_argument('config', help='Path to configuration file (JSON format)')
        parser.add_argument('--verbose', action='store_true', help='Enable verbose output')
        args = parser.parse_args()
        config = args.config
        verbose = args.verbose
    else:
        # args provided directly → expect dict or namespace
        config = args.get("config")
        verbose = args.get("verbose", False)

        if config is None:
            raise ValueError("Argument 'config' is required when calling main(args=...).")

    try:
        calculator = OptionCalculator(config)
        calculator.calculate()
        calculator.output_results()
        
        if verbose:
            print(f"\nCalculation completed successfully using config: {config}")
            
    except FileNotFoundError:
        print(f"Error: Configuration file '{config}' not found.", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    # Price a European call option
    # main({"config": "example_configs/european_call_output_console.json", "verbose": True})

    # Price an American put with verbose output
    # main({"config": "example_configs/american_put_output_console.json", "verbose": True})

    # Price an Asian option with results saved to CSV
    # main({"config": "example_configs/asian_call_output_console.json", "verbose": True})

    # Price a binary option
    # main({"config": "example_configs/binary_call_output_console.json", "verbose": True})

    main()
