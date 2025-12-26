"""Black-Scholes Geometric Brownian Motion model for underlying asset price simulation."""

import numpy as np
from typing import Tuple, Optional


class BlackScholesModel:
    """
    Black-Scholes model for simulating underlying asset prices using 
    Geometric Brownian Motion (GBM) under risk-neutral measure.
    """
    
    def __init__(self, S0: float, r: float, sigma: float, q: float = 0.0):
        """
        Initialize Black-Scholes model.
        
        Args:
            S0: Initial underlying price
            r: Risk-free rate (annualized)
            sigma: Volatility (annualized)
            q: Dividend yield (annualized, continuous)
        """
        self.S0 = S0
        self.r = r
        self.sigma = sigma
        self.q = q
        
    def simulate_paths(self, T: float, n_steps: int, n_paths: int, 
                      seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate price paths using Euler-Maruyama scheme for GBM.
        
        Under risk-neutral measure:
        dS_t = (r - q) * S_t * dt + sigma * S_t * dW_t
        
        Args:
            T: Time to maturity (years)
            n_steps: Number of time steps
            n_paths: Number of simulation paths
            seed: Random seed for reproducibility
            
        Returns:
            Array of shape (n_paths, n_steps + 1) containing simulated paths
        """
        if seed is not None:
            np.random.seed(seed)
        
        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)
        
        # Initialize paths array
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = self.S0
        
        # Generate random shocks for all paths and steps at once (more efficient)
        Z = np.random.standard_normal((n_paths, n_steps))
        
        # Simulate paths using Euler-Maruyama scheme
        for t in range(1, n_steps + 1):
            paths[:, t] = paths[:, t-1] * np.exp(
                (self.r - self.q - 0.5 * self.sigma**2) * dt + 
                self.sigma * sqrt_dt * Z[:, t-1]
            )
        
        return paths
    
    def simulate_gbm_exact(self, T: float, n_steps: int, n_paths: int,
                           seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate price paths using exact GBM solution.
        
        S_t = S_0 * exp((r - q - sigma^2/2) * t + sigma * W_t)
        
        Args:
            T: Time to maturity (years)
            n_steps: Number of time steps
            n_paths: Number of simulation paths
            seed: Random seed for reproducibility
            
        Returns:
            Array of shape (n_paths, n_steps + 1) containing simulated paths
        """
        if seed is not None:
            np.random.seed(seed)
        
        dt = T / n_steps
        time_grid = np.linspace(0, T, n_steps + 1)
        
        # Initialize paths array
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = self.S0
        
        # Generate Brownian motion increments
        dW = np.random.standard_normal((n_paths, n_steps)) * np.sqrt(dt)
        W = np.cumsum(dW, axis=1)
        
        # Apply exact GBM formula
        for t in range(1, n_steps + 1):
            paths[:, t] = self.S0 * np.exp(
                (self.r - self.q - 0.5 * self.sigma**2) * time_grid[t] + 
                self.sigma * W[:, t-1]
            )
        
        return paths
    
    def simulate_final_price(self, T: float, n_paths: int,
                            seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate only final prices at maturity T (more efficient for European options).
        
        Args:
            T: Time to maturity (years)
            n_paths: Number of simulations
            seed: Random seed for reproducibility
            
        Returns:
            Array of shape (n_paths,) containing final prices
        """
        if seed is not None:
            np.random.seed(seed)
        
        Z = np.random.standard_normal(n_paths)
        
        ST = self.S0 * np.exp(
            (self.r - self.q - 0.5 * self.sigma**2) * T + 
            self.sigma * np.sqrt(T) * Z
        )
        
        return ST
    
    def antithetic_paths(self, T: float, n_steps: int, n_paths: int,
                        seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate antithetic paths for variance reduction in Monte Carlo.
        
        Args:
            T: Time to maturity (years)
            n_steps: Number of time steps
            n_paths: Number of simulation paths (will generate 2*n_paths total)
            seed: Random seed for reproducibility
            
        Returns:
            Tuple of two arrays, each of shape (n_paths, n_steps + 1)
        """
        if seed is not None:
            np.random.seed(seed)
        
        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)
        
        # Initialize paths arrays
        paths1 = np.zeros((n_paths, n_steps + 1))
        paths2 = np.zeros((n_paths, n_steps + 1))
        paths1[:, 0] = self.S0
        paths2[:, 0] = self.S0
        
        # Generate random shocks
        Z = np.random.standard_normal((n_paths, n_steps))
        
        # Simulate both regular and antithetic paths
        for t in range(1, n_steps + 1):
            # Regular paths
            paths1[:, t] = paths1[:, t-1] * np.exp(
                (self.r - self.q - 0.5 * self.sigma**2) * dt + 
                self.sigma * sqrt_dt * Z[:, t-1]
            )
            
            # Antithetic paths (use -Z)
            paths2[:, t] = paths2[:, t-1] * np.exp(
                (self.r - self.q - 0.5 * self.sigma**2) * dt - 
                self.sigma * sqrt_dt * Z[:, t-1]
            )
        
        return paths1, paths2
