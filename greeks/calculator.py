"""Greeks calculator module for all option types."""

from typing import Dict, Any


class GreeksCalculator:
    """
    Unified Greeks calculator that works with any pricer.
    
    Delegates actual calculation to the pricer's methods, providing
    a consistent interface for all Greeks calculations.
    """
    
    def __init__(self, pricer: Any, config: Dict[str, Any]):
        """
        Initialize Greeks calculator.
        
        Args:
            pricer: Option pricer instance (European, American, Asian, or Binary)
            config: Configuration dictionary
        """
        self.pricer = pricer
        self.config = config
    
    def calculate_all(self) -> Dict[str, float]:
        """
        Calculate all Greeks for the option.
        
        Returns:
            Dictionary containing all Greeks values
        """
        greeks = {}
        
        # Calculate each Greek using the pricer's methods
        try:
            greeks['delta'] = self.pricer.delta()
        except Exception as e:
            greeks['delta'] = None
            greeks['delta_error'] = str(e)
        
        try:
            greeks['gamma'] = self.pricer.gamma()
        except Exception as e:
            greeks['gamma'] = None
            greeks['gamma_error'] = str(e)
        
        try:
            greeks['vega'] = self.pricer.vega()
        except Exception as e:
            greeks['vega'] = None
            greeks['vega_error'] = str(e)
        
        try:
            greeks['theta'] = self.pricer.theta()
        except Exception as e:
            greeks['theta'] = None
            greeks['theta_error'] = str(e)
        
        try:
            greeks['rho'] = self.pricer.rho()
        except Exception as e:
            greeks['rho'] = None
            greeks['rho_error'] = str(e)
        
        return greeks
    
    def calculate_delta(self) -> float:
        """
        Calculate Delta (∂V/∂S).
        
        Delta measures the rate of change of option value with respect to
        changes in the underlying asset's price.
        
        Returns:
            Delta value
        """
        return self.pricer.delta()
    
    def calculate_gamma(self) -> float:
        """
        Calculate Gamma (∂²V/∂S²).
        
        Gamma measures the rate of change of Delta with respect to
        changes in the underlying asset's price.
        
        Returns:
            Gamma value
        """
        return self.pricer.gamma()
    
    def calculate_vega(self) -> float:
        """
        Calculate Vega (∂V/∂σ).
        
        Vega measures the sensitivity of option value to changes in
        the underlying asset's implied volatility.
        
        Returns:
            Vega value (per 1% change in volatility)
        """
        return self.pricer.vega()
    
    def calculate_theta(self) -> float:
        """
        Calculate Theta (∂V/∂T).
        
        Theta measures the rate of decline in option value with
        the passage of time (time decay).
        
        Returns:
            Theta value (daily)
        """
        return self.pricer.theta()
    
    def calculate_rho(self) -> float:
        """
        Calculate Rho (∂V/∂r).
        
        Rho measures the sensitivity of option value to changes in
        the risk-free interest rate.
        
        Returns:
            Rho value (per 1% change in interest rate)
        """
        return self.pricer.rho()
    
    def calculate_finite_difference_greeks(self, greek_name: str, 
                                          parameter: str, 
                                          h: float = None) -> float:
        """
        Generic finite difference calculator for any Greek.
        
        This is a fallback method for pricers that don't have
        analytical Greeks formulas.
        
        Args:
            greek_name: Name of the Greek to calculate
            parameter: Parameter to vary ('S', 'sigma', 'r', 'T')
            h: Step size for finite difference (defaults to sensible values)
            
        Returns:
            Greek value calculated using finite differences
        """
        # Get current parameter value
        if parameter == 'S':
            current_val = self.pricer.S
            h = h or 0.01 * current_val
        elif parameter == 'sigma':
            current_val = self.pricer.sigma
            h = h or 0.01
        elif parameter == 'r':
            current_val = self.pricer.r
            h = h or 0.01
        elif parameter == 'T':
            current_val = self.pricer.T
            h = h or 1/365
        else:
            raise ValueError(f"Unknown parameter: {parameter}")
        
        # Save original value
        original_val = current_val
        
        # Calculate prices at perturbed values
        setattr(self.pricer, parameter, current_val + h)
        price_up = self.pricer.price()
        
        setattr(self.pricer, parameter, current_val - h)
        price_down = self.pricer.price()
        
        # Restore original value
        setattr(self.pricer, parameter, original_val)
        
        # Calculate finite difference
        if greek_name in ['delta', 'vega', 'theta', 'rho']:
            # First derivative - use central difference
            greek_value = (price_up - price_down) / (2 * h)
        elif greek_name == 'gamma':
            # Second derivative
            price_center = self.pricer.price()
            greek_value = (price_up - 2 * price_center + price_down) / (h**2)
        else:
            raise ValueError(f"Unknown Greek: {greek_name}")
        
        # Adjust for conventional scaling
        if parameter == 'sigma' and greek_name == 'vega':
            greek_value /= 100  # Per 1% change
        elif parameter == 'r' and greek_name == 'rho':
            greek_value /= 100  # Per 1% change
        elif parameter == 'T' and greek_name == 'theta':
            greek_value /= 365  # Daily theta
        
        return greek_value
    
    def validate_greeks(self, greeks: Dict[str, float]) -> Dict[str, Any]:
        """
        Validate calculated Greeks for reasonableness.
        
        Args:
            greeks: Dictionary of calculated Greeks
            
        Returns:
            Dictionary with validation results and warnings
        """
        validation = {'valid': True, 'warnings': []}
        
        # Check Delta bounds
        if greeks.get('delta') is not None:
            if self.config['option_type'] == 'call':
                if not (0 <= greeks['delta'] <= 1):
                    validation['warnings'].append(
                        f"Call delta {greeks['delta']:.4f} outside normal range [0,1]"
                    )
            else:  # put
                if not (-1 <= greeks['delta'] <= 0):
                    validation['warnings'].append(
                        f"Put delta {greeks['delta']:.4f} outside normal range [-1,0]"
                    )
        
        # Check Gamma is positive
        if greeks.get('gamma') is not None:
            if greeks['gamma'] < 0:
                validation['warnings'].append(
                    f"Gamma {greeks['gamma']:.4f} is negative (should be positive)"
                )
        
        # Check Vega is positive (for standard options)
        if greeks.get('vega') is not None:
            if self.config['option_style'] in ['european', 'american', 'asian']:
                if greeks['vega'] < 0:
                    validation['warnings'].append(
                        f"Vega {greeks['vega']:.4f} is negative (usually positive)"
                    )
        
        # Check Theta is negative (time decay)
        if greeks.get('theta') is not None:
            if self.config['option_style'] in ['european', 'american']:
                if greeks['theta'] > 0:
                    validation['warnings'].append(
                        f"Theta {greeks['theta']:.4f} is positive (usually negative for long options)"
                    )
        
        if validation['warnings']:
            validation['valid'] = False
        
        return validation
