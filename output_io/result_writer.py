"""Result writer module for formatting and outputting calculation results."""

import json
import csv
from typing import Dict, Any
from pathlib import Path
from datetime import datetime
from tabulate import tabulate


class ResultWriter:
    """
    Format and write option calculation results to console or file.
    
    Supports multiple output formats:
    - Console (human-readable table)
    - JSON (machine-readable)
    - CSV (spreadsheet-compatible)
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize result writer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.output_file = config.get('output_file', None)
        self.output_format = config.get('output_format', 'console')
        self.verbose = config.get('verbose', False)
    
    def write(self, results: Dict[str, Any]):
        """
        Write results based on configuration.
        
        Args:
            results: Dictionary containing calculation results
        """
        # Add timestamp to results
        results['calculation_time'] = datetime.now().isoformat()
        
        # Format results based on output configuration
        if self.output_file:
            # Determine format from file extension if not specified
            if self.output_format == 'console':
                file_ext = Path(self.output_file).suffix.lower()
                if file_ext == '.json':
                    self.output_format = 'json'
                elif file_ext == '.csv':
                    self.output_format = 'csv'
                else:
                    self.output_format = 'txt'
            
            # Write to file
            if self.output_format == 'json':
                self._write_json(results)
            elif self.output_format == 'csv':
                self._write_csv(results)
            else:
                self._write_text(results)
        else:
            # Write to console
            self._write_console(results)
    
    def _write_console(self, results: Dict[str, Any]):
        """
        Write results to console in human-readable format.
        
        Args:
            results: Dictionary containing calculation results
        """
        print("\n" + "="*60)
        print("OPTION CALCULATOR RESULTS")
        print("="*60)
        
        # Option details section
        print("\n--- Option Details ---")
        details_data = [
            ["Option Style", results.get('option_style', 'N/A').upper()],
            ["Option Type", results.get('option_type', 'N/A').upper()],
            ["Underlying Price", f"${results.get('underlying_price', 0):.2f}"],
            ["Strike Price", f"${results.get('strike_price', 0):.2f}"],
            ["Time to Expiry", f"{results.get('time_to_expiry', 0):.4f} years"],
            ["Risk-Free Rate", f"{results.get('risk_free_rate', 0)*100:.2f}%"],
            ["Volatility", f"{results.get('volatility', 0)*100:.2f}%"],
            ["Dividend Yield", f"{results.get('dividend_yield', 0)*100:.2f}%"],
        ]
        print(tabulate(details_data, tablefmt="plain"))
        
        # Pricing results section
        print("\n--- Pricing Results ---")
        price = results.get('price', 0)
        print(f"Theoretical Price: ${price:.4f}")
        
        # Add standard error for Monte Carlo methods
        if 'standard_error' in results and results['standard_error'] > 0:
            se = results['standard_error']
            print(f"Standard Error: ${se:.6f}")
            print(f"95% Confidence Interval: "
                  f"[${price - 1.96*se:.4f}, ${price + 1.96*se:.4f}]")
        
        # Greeks section
        print("\n--- Greeks ---")
        greeks_data = []
        
        if results.get('delta') is not None:
            greeks_data.append(["Delta", f"{results['delta']:.6f}"])
        if results.get('gamma') is not None:
            greeks_data.append(["Gamma", f"{results['gamma']:.6f}"])
        if results.get('vega') is not None:
            greeks_data.append(["Vega (per 1%)", f"{results['vega']:.6f}"])
        if results.get('theta') is not None:
            greeks_data.append(["Theta (daily)", f"{results['theta']:.6f}"])
        if results.get('rho') is not None:
            greeks_data.append(["Rho (per 1%)", f"{results['rho']:.6f}"])
        
        if greeks_data:
            print(tabulate(greeks_data, tablefmt="plain"))
        else:
            print("Greeks calculation failed or not available")
        
        # Additional information for specific option types
        if results.get('option_style') == 'asian':
            print(f"\nAveraging Type: {self.config.get('averaging_type', 'arithmetic')}")
            print(f"Time Steps: {self.config.get('monte_carlo_time_steps', 252)}")
        elif results.get('option_style') == 'binary':
            print(f"\nBinary Type: {self.config.get('binary_type', 'cash_or_nothing')}")
            if self.config.get('binary_type') == 'cash_or_nothing':
                print(f"Cash Amount: ${self.config.get('cash_amount', 1.0):.2f}")
        elif results.get('option_style') == 'barrier':
            print(f"\nBarrier Type: {self.config.get('barrier_type', 'down_and_out')}")
            print(f"Barrier Level: ${self.config.get('barrier_level', 0):.2f}")
        
        # Monte Carlo information
        if self.config.get('monte_carlo_simulations'):
            print(f"\nMonte Carlo Simulations: {self.config['monte_carlo_simulations']:,}")
        
        print("\n" + "="*60)
    
    def _write_json(self, results: Dict[str, Any]):
        """
        Write results to JSON file.
        
        Args:
            results: Dictionary containing calculation results
        """
        # Include configuration in output for reproducibility
        output = {
            'configuration': self.config,
            'results': results
        }
        
        with open(self.output_file, 'w') as f:
            json.dump(output, f, indent=2, default=str)
        
        print(f"Results written to: {self.output_file}")
    
    def _write_csv(self, results: Dict[str, Any]):
        """
        Write results to CSV file.
        
        Args:
            results: Dictionary containing calculation results
        """
        # Flatten the results dictionary for CSV
        flat_results = {
            'timestamp': results.get('calculation_time', ''),
            'option_style': results.get('option_style', ''),
            'option_type': results.get('option_type', ''),
            'underlying_price': results.get('underlying_price', 0),
            'strike_price': results.get('strike_price', 0),
            'time_to_expiry': results.get('time_to_expiry', 0),
            'risk_free_rate': results.get('risk_free_rate', 0),
            'volatility': results.get('volatility', 0),
            'dividend_yield': results.get('dividend_yield', 0),
            'theoretical_price': results.get('price', 0),
            'standard_error': results.get('standard_error', ''),
            'delta': results.get('delta', ''),
            'gamma': results.get('gamma', ''),
            'vega': results.get('vega', ''),
            'theta': results.get('theta', ''),
            'rho': results.get('rho', '')
        }
        
        # Write CSV with header
        with open(self.output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=flat_results.keys())
            writer.writeheader()
            writer.writerow(flat_results)
        
        print(f"Results written to: {self.output_file}")
    
    def _write_text(self, results: Dict[str, Any]):
        """
        Write results to text file (same format as console).
        
        Args:
            results: Dictionary containing calculation results
        """
        import sys
        from io import StringIO
        
        # Capture console output
        old_stdout = sys.stdout
        sys.stdout = buffer = StringIO()
        
        # Write to "console" (actually the buffer)
        self._write_console(results)
        
        # Get the output and restore stdout
        output = buffer.getvalue()
        sys.stdout = old_stdout
        
        # Write to file
        with open(self.output_file, 'w') as f:
            f.write(output)
        
        print(f"Results written to: {self.output_file}")
    
    def format_for_comparison(self, results_list: list) -> str:
        """
        Format multiple results for comparison.
        
        Args:
            results_list: List of result dictionaries
            
        Returns:
            Formatted comparison table
        """
        if not results_list:
            return "No results to compare"
        
        # Create comparison table
        headers = ['Parameter'] + [f"Result {i+1}" for i in range(len(results_list))]
        
        rows = []
        
        # Add key parameters
        params = ['option_style', 'option_type', 'underlying_price', 'strike_price',
                 'price', 'delta', 'gamma', 'vega', 'theta', 'rho']
        
        for param in params:
            row = [param.replace('_', ' ').title()]
            for result in results_list:
                value = result.get(param, 'N/A')
                if isinstance(value, float):
                    if param in ['price', 'underlying_price', 'strike_price']:
                        row.append(f"${value:.4f}")
                    elif param in ['delta', 'gamma', 'vega', 'theta', 'rho']:
                        row.append(f"{value:.6f}")
                    else:
                        row.append(f"{value:.4f}")
                else:
                    row.append(str(value))
            rows.append(row)
        
        return tabulate(rows, headers=headers, tablefmt="grid")
