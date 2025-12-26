"""Binary (Digital) option pricing using closed-form and Monte Carlo methods."""

import numpy as np
from scipy.stats import norm
from models.black_scholes import BlackScholesModel
from payoffs.payoff import BinaryPayoff


class BinaryPricer:
    """
    Binary (Digital) option pricer with closed-form solutions and Monte Carlo.
    
    Binary options pay a fixed amount if the option expires in-the-money,
    and nothing otherwise.
    """
    
    def __init__(self, S: float, K: float, T: float, r: float, 
                 sigma: float, q: float = 0.0, option_type: str = 'call',
                 binary_type: str = 'cash_or_nothing', cash_amount: float = 1.0,
                 n_simulations: int = 10000, time_steps: int = 1, seed: int = None):
        """
        Initialize Binary option pricer.
        
        Args:
            S: Current underlying price
            K: Strike price
            T: Time to expiry (years)
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield
            option_type: 'call' or 'put'
            binary_type: 'cash_or_nothing' or 'asset_or_nothing'
            cash_amount: Fixed cash payout for cash-or-nothing options
            n_simulations: Number of Monte Carlo simulations
            time_steps: Number of time steps (usually 1 for binary options)
            seed: Random seed for reproducibility
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.q = q
        self.option_type = option_type.lower()
        self.binary_type = binary_type.lower()
        self.cash_amount = cash_amount
        self.n_simulations = n_simulations
        self.time_steps = time_steps
        self.seed = seed
        
        # Calculate d1 and d2 for closed-form solutions
        if T > 0:
            self.d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
            self.d2 = self.d1 - sigma * np.sqrt(T)
        else:
            self.d1 = 0
            self.d2 = 0
        
        # Initialize components for Monte Carlo
        self.bs_model = BlackScholesModel(S, r, sigma, q)
        self.payoff = BinaryPayoff(K, option_type, binary_type, cash_amount)
        self.simulated_payoffs = None
    
    def price(self) -> float:
        """
        Calculate binary option price.
        Uses closed-form when available, Monte Carlo otherwise.
        
        Returns:
            Option price
        """
        # Use closed-form solutions when available
        if self.binary_type == 'cash_or_nothing':
            return self._price_cash_or_nothing_closed()
        elif self.binary_type == 'asset_or_nothing':
            return self._price_asset_or_nothing_closed()
        else:
            # Fallback to Monte Carlo for any extensions
            return self._price_monte_carlo()
    
    def _price_cash_or_nothing_closed(self) -> float:
        """
        Calculate cash-or-nothing binary option price using closed-form.
        
        Call: C * e^(-rT) * N(d2)
        Put:  C * e^(-rT) * N(-d2)
        
        Returns:
            Option price
        """
        if self.T <= 0:
            # Expired option
            if self.option_type == 'call':
                return self.cash_amount if self.S > self.K else 0
            else:
                return self.cash_amount if self.S < self.K else 0
        
        discount = np.exp(-self.r * self.T)
        
        if self.option_type == 'call':
            return self.cash_amount * discount * norm.cdf(self.d2)
        else:  # put
            return self.cash_amount * discount * norm.cdf(-self.d2)
    
    def _price_asset_or_nothing_closed(self) -> float:
        """
        Calculate asset-or-nothing binary option price using closed-form.
        
        Call: S * e^(-qT) * N(d1)
        Put:  S * e^(-qT) * N(-d1)
        
        Returns:
            Option price
        """
        if self.T <= 0:
            # Expired option
            if self.option_type == 'call':
                return self.S if self.S > self.K else 0
            else:
                return self.S if self.S < self.K else 0
        
        discount = np.exp(-self.q * self.T)
        
        if self.option_type == 'call':
            return self.S * discount * norm.cdf(self.d1)
        else:  # put
            return self.S * discount * norm.cdf(-self.d1)
    
    def _price_monte_carlo(self) -> float:
        """
        Calculate binary option price using Monte Carlo simulation.
        
        Returns:
            Option price
        """
        # Simulate final prices (more efficient for binary options)
        if self.time_steps == 1:
            final_prices = self.bs_model.simulate_final_price(
                self.T, self.n_simulations, self.seed
            )
        else:
            # Full path simulation if needed
            paths = self.bs_model.simulate_gbm_exact(
                self.T, self.time_steps, self.n_simulations, self.seed
            )
            final_prices = paths[:, -1]
        
        # Calculate payoffs
        payoffs = self.payoff.calculate(final_prices)
        self.simulated_payoffs = payoffs
        
        # Discount to present value
        option_price = np.exp(-self.r * self.T) * np.mean(payoffs)
        
        return option_price
    
    def standard_error(self) -> float:
        """
        Calculate standard error of Monte Carlo estimate.
        
        Returns:
            Standard error (0 for closed-form solutions)
        """
        # Return 0 for closed-form solutions
        if self.binary_type in ['cash_or_nothing', 'asset_or_nothing']:
            return 0.0
        
        # For Monte Carlo estimates
        if self.simulated_payoffs is None:
            self._price_monte_carlo()
        
        discounted_payoffs = np.exp(-self.r * self.T) * self.simulated_payoffs
        std_dev = np.std(discounted_payoffs)
        standard_error = std_dev / np.sqrt(self.n_simulations)
        
        return standard_error
    
    def delta(self) -> float:
        """
        Calculate Delta for binary options.
        
        For cash-or-nothing: ∂V/∂S = C * e^(-rT) * φ(d2) / (S * σ * √T)
        For asset-or-nothing: ∂V/∂S = e^(-qT) * N(d1) + S * e^(-qT) * φ(d1) / (S * σ * √T)
        
        Returns:
            Delta value
        """
        if self.T <= 0:
            return 0.0
        
        if self.binary_type == 'cash_or_nothing':
            factor = self.cash_amount * np.exp(-self.r * self.T) * norm.pdf(self.d2)
            delta_magnitude = factor / (self.S * self.sigma * np.sqrt(self.T))
            
            if self.option_type == 'call':
                return delta_magnitude
            else:  # put
                return -delta_magnitude
                
        elif self.binary_type == 'asset_or_nothing':
            if self.option_type == 'call':
                term1 = np.exp(-self.q * self.T) * norm.cdf(self.d1)
                term2 = self.S * np.exp(-self.q * self.T) * norm.pdf(self.d1) / \
                        (self.S * self.sigma * np.sqrt(self.T))
                return term1 + term2
            else:  # put
                term1 = -np.exp(-self.q * self.T) * norm.cdf(-self.d1)
                term2 = -self.S * np.exp(-self.q * self.T) * norm.pdf(-self.d1) / \
                        (self.S * self.sigma * np.sqrt(self.T))
                return term1 + term2
        else:
            # Use finite differences for non-standard binary options
            h = 0.01 * self.S
            pricer_up = BinaryPricer(self.S + h, self.K, self.T, self.r,
                                     self.sigma, self.q, self.option_type,
                                     self.binary_type, self.cash_amount,
                                     self.n_simulations, self.time_steps, self.seed)
            pricer_down = BinaryPricer(self.S - h, self.K, self.T, self.r,
                                       self.sigma, self.q, self.option_type,
                                       self.binary_type, self.cash_amount,
                                       self.n_simulations, self.time_steps, self.seed)
            return (pricer_up.price() - pricer_down.price()) / (2 * h)
    
    def gamma(self) -> float:
        """
        Calculate Gamma for binary options.
        Binary options have discontinuous payoffs, leading to spiky gamma near the strike.
        
        Returns:
            Gamma value
        """
        if self.T <= 0:
            return 0.0
        
        # For standard binary options, we can derive gamma analytically
        # But it's complex, so we use finite differences
        h = 0.001 * self.S  # Smaller h for better accuracy near discontinuity
        
        pricer_up = BinaryPricer(self.S + h, self.K, self.T, self.r,
                                 self.sigma, self.q, self.option_type,
                                 self.binary_type, self.cash_amount,
                                 self.n_simulations, self.time_steps, self.seed)
        pricer_center = self
        pricer_down = BinaryPricer(self.S - h, self.K, self.T, self.r,
                                   self.sigma, self.q, self.option_type,
                                   self.binary_type, self.cash_amount,
                                   self.n_simulations, self.time_steps, self.seed)
        
        V_up = pricer_up.price()
        V_center = pricer_center.price()
        V_down = pricer_down.price()
        
        gamma = (V_up - 2 * V_center + V_down) / (h**2)
        return gamma
    
    def vega(self) -> float:
        """
        Calculate Vega for binary options.
        
        Returns:
            Vega value (per 1% change in volatility)
        """
        if self.T <= 0:
            return 0.0
        
        if self.binary_type == 'cash_or_nothing':
            # Analytical vega for cash-or-nothing
            factor = -self.cash_amount * np.exp(-self.r * self.T) * norm.pdf(self.d2) * self.d1
            vega = factor / self.sigma
            
            if self.option_type == 'put':
                vega = -vega
            
            return vega / 100  # Per 1% change
            
        else:
            # Use finite differences for other types
            h = 0.01
            pricer_up = BinaryPricer(self.S, self.K, self.T, self.r,
                                     self.sigma + h, self.q, self.option_type,
                                     self.binary_type, self.cash_amount,
                                     self.n_simulations, self.time_steps, self.seed)
            pricer_down = BinaryPricer(self.S, self.K, self.T, self.r,
                                       self.sigma - h, self.q, self.option_type,
                                       self.binary_type, self.cash_amount,
                                       self.n_simulations, self.time_steps, self.seed)
            return (pricer_up.price() - pricer_down.price()) / (2 * 100)
    
    def theta(self) -> float:
        """
        Calculate Theta for binary options.
        
        Returns:
            Theta value (daily)
        """
        h = 1 / 365  # One day
        
        V_now = self.price()
        
        if self.T > h:
            pricer_later = BinaryPricer(self.S, self.K, self.T - h, self.r,
                                        self.sigma, self.q, self.option_type,
                                        self.binary_type, self.cash_amount,
                                        self.n_simulations, self.time_steps, self.seed)
            V_later = pricer_later.price()
            theta = (V_later - V_now) / 365
        else:
            theta = 0.0
        
        return theta
    
    def rho(self) -> float:
        """
        Calculate Rho for binary options.
        
        Returns:
            Rho value (per 1% change in interest rate)
        """
        if self.T <= 0:
            return 0.0
        
        if self.binary_type == 'cash_or_nothing':
            # Analytical rho for cash-or-nothing
            base_value = self.cash_amount * np.exp(-self.r * self.T)
            
            if self.option_type == 'call':
                term1 = -self.T * base_value * norm.cdf(self.d2)
                term2 = base_value * norm.pdf(self.d2) * np.sqrt(self.T) / self.sigma
                rho = term1 + term2
            else:  # put
                term1 = -self.T * base_value * norm.cdf(-self.d2)
                term2 = -base_value * norm.pdf(-self.d2) * np.sqrt(self.T) / self.sigma
                rho = term1 + term2
            
            return rho / 100  # Per 1% change
            
        else:
            # Use finite differences for other types
            h = 0.01
            pricer_up = BinaryPricer(self.S, self.K, self.T, self.r + h,
                                     self.sigma, self.q, self.option_type,
                                     self.binary_type, self.cash_amount,
                                     self.n_simulations, self.time_steps, self.seed)
            pricer_down = BinaryPricer(self.S, self.K, self.T, max(self.r - h, 0),
                                       self.sigma, self.q, self.option_type,
                                       self.binary_type, self.cash_amount,
                                       self.n_simulations, self.time_steps, self.seed)
            
            if self.r > h:
                return (pricer_up.price() - pricer_down.price()) / (2 * 100)
            else:
                return (pricer_up.price() - self.price()) / 100
