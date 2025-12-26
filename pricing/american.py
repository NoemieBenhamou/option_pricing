"""American option pricing using binomial tree method."""

import numpy as np
from pricing.european import EuropeanPricer


class AmericanPricer:
    """
    American option pricer using Cox-Ross-Rubinstein (CRR) binomial tree.
    
    American options can be exercised at any time before expiry, so we need
    to check for early exercise at each node in the tree.
    """
    
    def __init__(self, S: float, K: float, T: float, r: float, 
                 sigma: float, q: float = 0.0, option_type: str = 'call',
                 steps: int = 100):
        """
        Initialize American option pricer.
        
        Args:
            S: Current underlying price
            K: Strike price
            T: Time to expiry (years)
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield
            option_type: 'call' or 'put'
            steps: Number of time steps in the binomial tree
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.q = q
        self.option_type = option_type.lower()
        self.steps = steps
        
        # Calculate binomial parameters
        self.dt = T / steps
        self.u = np.exp(sigma * np.sqrt(self.dt))  # Up factor
        self.d = 1 / self.u  # Down factor
        self.p = (np.exp((r - q) * self.dt) - self.d) / (self.u - self.d)  # Risk-neutral probability
        
    def price(self) -> float:
        """
        Calculate American option price using binomial tree.
        
        Returns:
            Option price
        """
        # Special case: non-dividend-paying call
        # For non-dividend-paying calls, American and European values are equal
        # since early exercise is never optimal
        if self.option_type == 'call' and abs(self.q) < 1e-12:
            euro = EuropeanPricer(self.S, self.K, self.T,
                                 self.r, self.sigma, self.q,
                                 'call').price()
            return euro
        
        n = self.steps
        
        # Initialize asset prices at maturity
        asset_prices = np.zeros(n + 1)
        for i in range(n + 1):
            asset_prices[i] = self.S * (self.u ** (n - i)) * (self.d ** i)
        
        # Initialize option values at maturity
        option_values = np.zeros(n + 1)
        for i in range(n + 1):
            if self.option_type == 'call':
                option_values[i] = max(asset_prices[i] - self.K, 0)
            else:  # put
                option_values[i] = max(self.K - asset_prices[i], 0)
        
        # Backward induction through the tree
        for j in range(n - 1, -1, -1):
            for i in range(j + 1):
                # Calculate asset price at this node
                asset_price = self.S * (self.u ** (j - i)) * (self.d ** i)
                
                # Calculate continuation value (discounted expected value)
                continuation_value = np.exp(-self.r * self.dt) * (
                    self.p * option_values[i] + (1 - self.p) * option_values[i + 1]
                )
                
                # Calculate exercise value
                if self.option_type == 'call':
                    exercise_value = max(asset_price - self.K, 0)
                else:  # put
                    exercise_value = max(self.K - asset_price, 0)
                
                # American option value is max of continuation and exercise
                option_values[i] = max(continuation_value, exercise_value)
        
        return option_values[0]
    
    def delta(self) -> float:
        """
        Calculate Delta using finite differences on the binomial tree.
        
        Returns:
            Delta value
        """
        # Use a 2-step tree for delta calculation
        n = 2
        dt = self.T / n
        u = np.exp(self.sigma * np.sqrt(dt))
        d = 1 / u
        p = (np.exp((self.r - self.q) * dt) - d) / (u - d)
        
        # Calculate option values at t=1
        S_up = self.S * u
        S_down = self.S * d
        
        # Create pricers for up and down nodes
        pricer_up = AmericanPricer(S_up, self.K, self.T - dt, self.r, 
                                   self.sigma, self.q, self.option_type, self.steps)
        pricer_down = AmericanPricer(S_down, self.K, self.T - dt, self.r,
                                     self.sigma, self.q, self.option_type, self.steps)
        
        V_up = pricer_up.price()
        V_down = pricer_down.price()
        
        # Delta = (V_up - V_down) / (S_up - S_down)
        delta = (V_up - V_down) / (S_up - S_down)
        return delta
    
    def gamma(self) -> float:
        """
        Calculate Gamma using finite differences.
        
        Returns:
            Gamma value
        """
        h = 0.01 * self.S  # Small change in S
        
        # Calculate option values at S+h, S, S-h
        pricer_up = AmericanPricer(self.S + h, self.K, self.T, self.r,
                                   self.sigma, self.q, self.option_type, self.steps)
        pricer_center = self
        pricer_down = AmericanPricer(self.S - h, self.K, self.T, self.r,
                                     self.sigma, self.q, self.option_type, self.steps)
        
        V_up = pricer_up.price()
        V_center = pricer_center.price()
        V_down = pricer_down.price()
        
        # Gamma = (V_up - 2*V_center + V_down) / h^2
        gamma = (V_up - 2 * V_center + V_down) / (h ** 2)
        return gamma
    
    def vega(self) -> float:
        """
        Calculate Vega using finite differences.
        
        Returns:
            Vega value (per 1% change in volatility)
        """
        h = 0.01  # 1% change in volatility
        
        # Calculate option values at sigma+h and sigma-h
        pricer_up = AmericanPricer(self.S, self.K, self.T, self.r,
                                   self.sigma + h, self.q, self.option_type, self.steps)
        pricer_down = AmericanPricer(self.S, self.K, self.T, self.r,
                                     self.sigma - h, self.q, self.option_type, self.steps)
        
        V_up = pricer_up.price()
        V_down = pricer_down.price()
        
        # Vega = (V_up - V_down) / (2 * h)
        vega = (V_up - V_down) / (2 * 100)  # Divide by 100 for per 1% change
        return vega
    
    def theta(self) -> float:
        """
        Calculate Theta using finite differences.
        
        Returns:
            Theta value (daily)
        """
        h = 1 / 365  # One day
        
        # Calculate option values at T and T-h
        V_now = self.price()
        
        if self.T > h:
            pricer_later = AmericanPricer(self.S, self.K, self.T - h, self.r,
                                         self.sigma, self.q, self.option_type, self.steps)
            V_later = pricer_later.price()
            theta = (V_later - V_now) / 365  # Daily theta
        else:
            theta = 0.0
        
        return theta
    
    def rho(self) -> float:
        """
        Calculate Rho using finite differences.
        
        Returns:
            Rho value (per 1% change in interest rate)
        """
        h = 0.01  # 1% change in interest rate
        
        # Calculate option values at r+h and r-h
        pricer_up = AmericanPricer(self.S, self.K, self.T, self.r + h,
                                   self.sigma, self.q, self.option_type, self.steps)
        pricer_down = AmericanPricer(self.S, self.K, self.T, max(self.r - h, 0),
                                     self.sigma, self.q, self.option_type, self.steps)
        
        V_up = pricer_up.price()
        V_down = pricer_down.price()
        
        # Rho = (V_up - V_down) / (2 * h)
        if self.r > h:
            rho = (V_up - V_down) / (2 * 100)  # Divide by 100 for per 1% change
        else:
            rho = (V_up - self.price()) / 100
        
        return rho
    
    def early_exercise_boundary(self) -> dict:
        """
        Calculate the early exercise boundary for American options.
        
        Returns:
            Dictionary with time points and corresponding critical stock prices
        """
        n = self.steps
        times = []
        boundaries = []
        
        for j in range(n):
            t = j * self.dt
            critical_found = False
            
            # Search for the critical stock price at this time
            for i in range(j + 1):
                S_node = self.S * (self.u ** (j - i)) * (self.d ** i)
                
                # Check if early exercise is optimal at this node
                if self.option_type == 'call':
                    intrinsic = max(S_node - self.K, 0)
                else:  # put
                    intrinsic = max(self.K - S_node, 0)
                
                # We would need to store the continuation values during pricing
                # For simplicity, we'll approximate here
                if intrinsic > 0 and not critical_found:
                    times.append(t)
                    boundaries.append(S_node)
                    critical_found = True
                    break
        
        return {'times': times, 'boundaries': boundaries}
