"""Payoff functions for various option types."""

import numpy as np
from abc import ABC, abstractmethod
from typing import Union


class Payoff(ABC):
    """Abstract base class for option payoffs."""
    
    @abstractmethod
    def calculate(self, S: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Calculate payoff given spot price(s)."""
        pass


class EuropeanPayoff(Payoff):
    """European option payoff: max(S-K, 0) for call, max(K-S, 0) for put."""
    
    def __init__(self, strike: float, option_type: str):
        """
        Initialize European payoff.
        
        Args:
            strike: Strike price
            option_type: 'call' or 'put'
        """
        self.strike = strike
        self.option_type = option_type.lower()
        
    def calculate(self, S: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Calculate European option payoff."""
        if self.option_type == 'call':
            return np.maximum(S - self.strike, 0)
        elif self.option_type == 'put':
            return np.maximum(self.strike - S, 0)
        else:
            raise ValueError(f"Invalid option type: {self.option_type}")


class AmericanPayoff(EuropeanPayoff):
    """American option payoff (same as European but can be exercised early)."""
    pass  # Inherits everything from EuropeanPayoff


class AsianPayoff(Payoff):
    """Asian option payoff based on average price."""
    
    def __init__(self, strike: float, option_type: str, averaging_type: str = 'arithmetic'):
        """
        Initialize Asian payoff.
        
        Args:
            strike: Strike price
            option_type: 'call' or 'put'
            averaging_type: 'arithmetic' or 'geometric'
        """
        self.strike = strike
        self.option_type = option_type.lower()
        self.averaging_type = averaging_type.lower()
        
    def calculate(self, paths: np.ndarray) -> np.ndarray:
        """
        Calculate Asian option payoff.
        
        Args:
            paths: Array of shape (n_paths, n_steps + 1) containing price paths
            
        Returns:
            Array of payoffs for each path
        """
        # Calculate average price for each path
        if self.averaging_type == 'arithmetic':
            avg_prices = np.mean(paths[:, 1:], axis=1)  # Exclude initial price
        elif self.averaging_type == 'geometric':
            avg_prices = np.exp(np.mean(np.log(paths[:, 1:]), axis=1))
        else:
            raise ValueError(f"Invalid averaging type: {self.averaging_type}")
        
        # Calculate payoff based on average
        if self.option_type == 'call':
            return np.maximum(avg_prices - self.strike, 0)
        elif self.option_type == 'put':
            return np.maximum(self.strike - avg_prices, 0)
        else:
            raise ValueError(f"Invalid option type: {self.option_type}")


class BinaryPayoff(Payoff):
    """Binary (digital) option payoff."""
    
    def __init__(self, strike: float, option_type: str, 
                 binary_type: str = 'cash_or_nothing', cash_amount: float = 1.0):
        """
        Initialize Binary payoff.
        
        Args:
            strike: Strike price
            option_type: 'call' or 'put'
            binary_type: 'cash_or_nothing' or 'asset_or_nothing'
            cash_amount: Cash payout for cash-or-nothing options
        """
        self.strike = strike
        self.option_type = option_type.lower()
        self.binary_type = binary_type.lower()
        self.cash_amount = cash_amount
        
    def calculate(self, S: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Calculate binary option payoff."""
        if self.binary_type == 'cash_or_nothing':
            if self.option_type == 'call':
                return np.where(S > self.strike, self.cash_amount, 0)
            elif self.option_type == 'put':
                return np.where(S < self.strike, self.cash_amount, 0)
            else:
                raise ValueError(f"Invalid option type: {self.option_type}")
                
        elif self.binary_type == 'asset_or_nothing':
            if self.option_type == 'call':
                return np.where(S > self.strike, S, 0)
            elif self.option_type == 'put':
                return np.where(S < self.strike, S, 0)
            else:
                raise ValueError(f"Invalid option type: {self.option_type}")
        else:
            raise ValueError(f"Invalid binary type: {self.binary_type}")


class BarrierPayoff(Payoff):
    """Barrier option payoff."""
    
    def __init__(self, strike: float, barrier: float, option_type: str,
                 barrier_type: str = 'down_and_out'):
        """
        Initialize Barrier payoff.
        
        Args:
            strike: Strike price
            barrier: Barrier level
            option_type: 'call' or 'put'
            barrier_type: 'down_and_out', 'up_and_out', 'down_and_in', 'up_and_in'
        """
        self.strike = strike
        self.barrier = barrier
        self.option_type = option_type.lower()
        self.barrier_type = barrier_type.lower()
        
    def calculate(self, paths: np.ndarray) -> np.ndarray:
        """
        Calculate barrier option payoff.
        
        Args:
            paths: Array of shape (n_paths, n_steps + 1) containing price paths
            
        Returns:
            Array of payoffs for each path
        """
        final_prices = paths[:, -1]
        
        # Check if barrier was breached for each path
        if 'down' in self.barrier_type:
            breached = np.any(paths <= self.barrier, axis=1)
        else:  # 'up' in barrier_type
            breached = np.any(paths >= self.barrier, axis=1)
        
        # Calculate vanilla payoff
        if self.option_type == 'call':
            vanilla_payoff = np.maximum(final_prices - self.strike, 0)
        elif self.option_type == 'put':
            vanilla_payoff = np.maximum(self.strike - final_prices, 0)
        else:
            raise ValueError(f"Invalid option type: {self.option_type}")
        
        # Apply barrier condition
        if 'out' in self.barrier_type:
            # Knock-out: payoff is zero if barrier is breached
            return np.where(breached, 0, vanilla_payoff)
        else:  # 'in' in barrier_type
            # Knock-in: payoff exists only if barrier is breached
            return np.where(breached, vanilla_payoff, 0)
