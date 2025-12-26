"""European option pricing using Black-Scholes closed-form formulas."""

import numpy as np
from scipy.stats import norm
from typing import Optional


class EuropeanPricer:
    """
    European option pricer using Black-Scholes-Merton closed-form formulas.
    
    Formulas:
    Call: C = S0 * e^(-qT) * N(d1) - K * e^(-rT) * N(d2)
    Put:  P = K * e^(-rT) * N(-d2) - S0 * e^(-qT) * N(-d1)
    
    Where:
    d1 = [ln(S0/K) + (r - q + σ²/2)T] / (σ√T)
    d2 = d1 - σ√T
    """
    
    def __init__(self, S: float, K: float, T: float, r: float, 
                 sigma: float, q: float = 0.0, option_type: str = 'call'):
        """
        Initialize European option pricer.
        
        Args:
            S: Current underlying price
            K: Strike price
            T: Time to expiry (years)
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield
            option_type: 'call' or 'put'
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.q = q
        self.option_type = option_type.lower()
        
        # Pre-calculate d1 and d2 for efficiency
        self._calculate_d1_d2()
        
    def _calculate_d1_d2(self):
        """Calculate d1 and d2 parameters."""
        if self.T <= 0:
            # Handle edge case for expired options
            self.d1 = 0
            self.d2 = 0
        else:
            self.d1 = (np.log(self.S / self.K) + 
                      (self.r - self.q + 0.5 * self.sigma**2) * self.T) / \
                     (self.sigma * np.sqrt(self.T))
            self.d2 = self.d1 - self.sigma * np.sqrt(self.T)
    
    def price(self) -> float:
        """
        Calculate option price using Black-Scholes formula.
        
        Returns:
            Option price
        """
        if self.T <= 0:
            # Expired option - return intrinsic value
            if self.option_type == 'call':
                return max(self.S - self.K, 0)
            else:
                return max(self.K - self.S, 0)
        
        if self.option_type == 'call':
            price = (self.S * np.exp(-self.q * self.T) * norm.cdf(self.d1) - 
                    self.K * np.exp(-self.r * self.T) * norm.cdf(self.d2))
        elif self.option_type == 'put':
            price = (self.K * np.exp(-self.r * self.T) * norm.cdf(-self.d2) - 
                    self.S * np.exp(-self.q * self.T) * norm.cdf(-self.d1))
        else:
            raise ValueError(f"Invalid option type: {self.option_type}")
        
        return price
    
    def delta(self) -> float:
        """
        Calculate Delta (∂V/∂S).
        
        Returns:
            Delta value
        """
        if self.T <= 0:
            # Expired option
            if self.option_type == 'call':
                return 1.0 if self.S > self.K else 0.0
            else:
                return -1.0 if self.S < self.K else 0.0
        
        if self.option_type == 'call':
            return np.exp(-self.q * self.T) * norm.cdf(self.d1)
        else:
            return -np.exp(-self.q * self.T) * norm.cdf(-self.d1)
    
    def gamma(self) -> float:
        """
        Calculate Gamma (∂²V/∂S²).
        
        Returns:
            Gamma value
        """
        if self.T <= 0:
            return 0.0
        
        return (np.exp(-self.q * self.T) * norm.pdf(self.d1)) / \
               (self.S * self.sigma * np.sqrt(self.T))
    
    def vega(self) -> float:
        """
        Calculate Vega (∂V/∂σ).
        Note: Vega is typically expressed per 1% change in volatility.
        
        Returns:
            Vega value
        """
        if self.T <= 0:
            return 0.0
        
        vega = self.S * np.exp(-self.q * self.T) * norm.pdf(self.d1) * np.sqrt(self.T)
        return vega / 100  # Convert to per 1% change
    
    def theta(self) -> float:
        """
        Calculate Theta (∂V/∂T).
        Note: Theta is typically expressed as daily decay (divide by 365).
        
        Returns:
            Theta value (daily)
        """
        if self.T <= 0:
            return 0.0
        
        term1 = -(self.S * np.exp(-self.q * self.T) * norm.pdf(self.d1) * self.sigma) / \
                (2 * np.sqrt(self.T))
        
        if self.option_type == 'call':
            term2 = -self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(self.d2)
            term3 = self.q * self.S * np.exp(-self.q * self.T) * norm.cdf(self.d1)
            theta = term1 + term2 + term3
        else:
            term2 = self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(-self.d2)
            term3 = -self.q * self.S * np.exp(-self.q * self.T) * norm.cdf(-self.d1)
            theta = term1 + term2 + term3
        
        return theta / 365  # Convert to daily theta
    
    def rho(self) -> float:
        """
        Calculate Rho (∂V/∂r).
        Note: Rho is typically expressed per 1% change in interest rate.
        
        Returns:
            Rho value
        """
        if self.T <= 0:
            return 0.0
        
        if self.option_type == 'call':
            rho = self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(self.d2)
        else:
            rho = -self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(-self.d2)
        
        return rho / 100  # Convert to per 1% change
    
    def implied_volatility(self, market_price: float, 
                          max_iterations: int = 100,
                          tolerance: float = 1e-6) -> Optional[float]:
        """
        Calculate implied volatility using Newton-Raphson method.
        
        Args:
            market_price: Observed market price of the option
            max_iterations: Maximum number of iterations
            tolerance: Convergence tolerance
            
        Returns:
            Implied volatility if converged, None otherwise
        """
        # Initial guess using Brenner-Subrahmanyam approximation
        sigma_est = np.sqrt(2 * np.pi / self.T) * (market_price / self.S)
        
        for _ in range(max_iterations):
            # Save current sigma and calculate price
            self.sigma = sigma_est
            self._calculate_d1_d2()
            
            price = self.price()
            vega_val = self.vega() * 100  # Get raw vega (not per 1%)
            
            # Check for convergence
            price_diff = price - market_price
            if abs(price_diff) < tolerance:
                return sigma_est
            
            # Newton-Raphson update
            if abs(vega_val) < 1e-10:  # Avoid division by very small vega
                return None
            
            sigma_est = sigma_est - price_diff / vega_val
            
            # Ensure volatility stays positive
            sigma_est = max(sigma_est, 1e-6)
        
        return None  # Did not converge
