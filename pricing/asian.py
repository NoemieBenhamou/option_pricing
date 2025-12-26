"""Asian option pricing using Monte Carlo simulation."""

import numpy as np
from models.black_scholes import BlackScholesModel
from payoffs.payoff import AsianPayoff


class AsianPricer:
    """
    Asian option pricer using Monte Carlo simulation.
    
    Asian options have payoffs based on the average price of the underlying
    over the option's lifetime, rather than just the final price.
    """
    
    def __init__(self, S: float, K: float, T: float, r: float, 
                 sigma: float, q: float = 0.0, option_type: str = 'call',
                 n_simulations: int = 10000, time_steps: int = 252,
                 averaging_type: str = 'arithmetic', seed: int = None):
        """
        Initialize Asian option pricer.
        
        Args:
            S: Current underlying price
            K: Strike price
            T: Time to expiry (years)
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield
            option_type: 'call' or 'put'
            n_simulations: Number of Monte Carlo paths
            time_steps: Number of time steps per path (252 = daily for 1 year)
            averaging_type: 'arithmetic' or 'geometric'
            seed: Random seed for reproducibility
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.q = q
        self.option_type = option_type.lower()
        self.n_simulations = n_simulations
        self.time_steps = time_steps
        self.averaging_type = averaging_type.lower()
        self.seed = seed
        
        # Initialize Black-Scholes model for path simulation
        self.bs_model = BlackScholesModel(S, r, sigma, q)
        
        # Initialize payoff calculator
        self.payoff = AsianPayoff(K, option_type, averaging_type)
        
        # Store simulation results for later analysis
        self.simulated_payoffs = None
        
    def price(self) -> float:
        """
        Calculate Asian option price using Monte Carlo simulation.
        
        Returns:
            Option price
        """
        # Simulate price paths
        paths = self.bs_model.simulate_gbm_exact(
            self.T, self.time_steps, self.n_simulations, self.seed
        )
        
        # Calculate payoffs for each path
        payoffs = self.payoff.calculate(paths)
        self.simulated_payoffs = payoffs
        
        # Discount average payoff to present value
        option_price = np.exp(-self.r * self.T) * np.mean(payoffs)
        
        return option_price
    
    def price_with_control_variate(self) -> float:
        """
        Calculate Asian option price using control variate variance reduction.
        Uses geometric average Asian option as control variate.
        
        Returns:
            Option price with reduced variance
        """
        # Simulate price paths
        paths = self.bs_model.simulate_gbm_exact(
            self.T, self.time_steps, self.n_simulations, self.seed
        )
        
        # Calculate arithmetic average payoffs (what we want)
        arith_payoff = AsianPayoff(self.K, self.option_type, 'arithmetic')
        arith_payoffs = arith_payoff.calculate(paths)
        
        # Calculate geometric average payoffs (control variate)
        geo_payoff = AsianPayoff(self.K, self.option_type, 'geometric')
        geo_payoffs = geo_payoff.calculate(paths)
        
        # Calculate theoretical price of geometric Asian (has closed form)
        geo_theoretical = self._geometric_asian_price()
        
        # Calculate Monte Carlo price of geometric Asian
        geo_mc = np.exp(-self.r * self.T) * np.mean(geo_payoffs)
        
        # Apply control variate correction
        # Cov(X, Y) where X = arithmetic payoffs, Y = geometric payoffs
        cov_xy = np.cov(arith_payoffs, geo_payoffs)[0, 1]
        var_y = np.var(geo_payoffs)
        
        # Optimal beta for variance reduction
        if var_y > 0:
            beta = cov_xy / var_y
        else:
            beta = 0
        
        # Corrected payoffs
        corrected_payoffs = arith_payoffs - beta * (geo_payoffs - np.mean(geo_payoffs))
        
        # Add theoretical vs MC difference for geometric
        adjustment = beta * (geo_theoretical - geo_mc) * np.exp(self.r * self.T)
        
        # Final price
        option_price = np.exp(-self.r * self.T) * (np.mean(corrected_payoffs) + adjustment)
        
        return option_price
    
    def _geometric_asian_price(self) -> float:
        """
        Calculate theoretical price of geometric Asian option.
        
        Geometric Asian options have closed-form solutions under Black-Scholes.
        
        Returns:
            Theoretical price of geometric Asian option
        """
        # Adjusted parameters for geometric average
        sigma_a = self.sigma / np.sqrt(3)
        mu_a = (self.r - self.q - 0.5 * self.sigma**2) / 2
        
        # Use Black-Scholes formula with adjusted parameters
        from pricing.european import EuropeanPricer
        
        # Adjusted spot price
        S_a = self.S * np.exp((mu_a - self.r + 0.5 * sigma_a**2) * self.T)
        
        geo_pricer = EuropeanPricer(S_a, self.K, self.T, self.r, sigma_a, 0, self.option_type)
        return geo_pricer.price()
    
    def standard_error(self) -> float:
        """
        Calculate standard error of the Monte Carlo estimate.
        
        Returns:
            Standard error
        """
        if self.simulated_payoffs is None:
            self.price()  # Run simulation if not already done
        
        discounted_payoffs = np.exp(-self.r * self.T) * self.simulated_payoffs
        std_dev = np.std(discounted_payoffs)
        standard_error = std_dev / np.sqrt(self.n_simulations)
        
        return standard_error
    
    def confidence_interval(self, confidence_level: float = 0.95) -> tuple:
        """
        Calculate confidence interval for the option price.
        
        Args:
            confidence_level: Confidence level (default 95%)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        from scipy import stats
        
        price = self.price()
        se = self.standard_error()
        
        # Calculate z-score for confidence level
        z = stats.norm.ppf((1 + confidence_level) / 2)
        
        lower_bound = price - z * se
        upper_bound = price + z * se
        
        return (lower_bound, upper_bound)
    
    def delta(self) -> float:
        """
        Calculate Delta using finite differences with Monte Carlo.
        
        Returns:
            Delta value
        """
        h = 0.01 * self.S  # 1% of spot price
        
        # Price at S + h
        pricer_up = AsianPricer(self.S + h, self.K, self.T, self.r,
                                self.sigma, self.q, self.option_type,
                                self.n_simulations, self.time_steps,
                                self.averaging_type, self.seed)
        V_up = pricer_up.price()
        
        # Price at S - h
        pricer_down = AsianPricer(self.S - h, self.K, self.T, self.r,
                                  self.sigma, self.q, self.option_type,
                                  self.n_simulations, self.time_steps,
                                  self.averaging_type, self.seed)
        V_down = pricer_down.price()
        
        # Central difference
        delta = (V_up - V_down) / (2 * h)
        return delta
    
    def gamma(self) -> float:
        """
        Calculate Gamma using finite differences with Monte Carlo.
        
        Returns:
            Gamma value
        """
        h = 0.01 * self.S  # 1% of spot price
        
        # Price at S + h
        pricer_up = AsianPricer(self.S + h, self.K, self.T, self.r,
                                self.sigma, self.q, self.option_type,
                                self.n_simulations, self.time_steps,
                                self.averaging_type, self.seed)
        V_up = pricer_up.price()
        
        # Price at S
        V_center = self.price()
        
        # Price at S - h
        pricer_down = AsianPricer(self.S - h, self.K, self.T, self.r,
                                  self.sigma, self.q, self.option_type,
                                  self.n_simulations, self.time_steps,
                                  self.averaging_type, self.seed)
        V_down = pricer_down.price()
        
        # Second derivative
        gamma = (V_up - 2 * V_center + V_down) / (h**2)
        return gamma
    
    def vega(self) -> float:
        """
        Calculate Vega using finite differences with Monte Carlo.
        
        Returns:
            Vega value (per 1% change in volatility)
        """
        h = 0.01  # 1% change
        
        # Price at sigma + h
        pricer_up = AsianPricer(self.S, self.K, self.T, self.r,
                                self.sigma + h, self.q, self.option_type,
                                self.n_simulations, self.time_steps,
                                self.averaging_type, self.seed)
        V_up = pricer_up.price()
        
        # Price at sigma - h
        pricer_down = AsianPricer(self.S, self.K, self.T, self.r,
                                  self.sigma - h, self.q, self.option_type,
                                  self.n_simulations, self.time_steps,
                                  self.averaging_type, self.seed)
        V_down = pricer_down.price()
        
        # Central difference (per 1% change)
        vega = (V_up - V_down) / (2 * 100)
        return vega
    
    def theta(self) -> float:
        """
        Calculate Theta using finite differences with Monte Carlo.
        
        Returns:
            Theta value (daily)
        """
        h = 1 / 365  # One day
        
        # Current price
        V_now = self.price()
        
        # Price with one day less to expiry
        if self.T > h:
            pricer_later = AsianPricer(self.S, self.K, self.T - h, self.r,
                                       self.sigma, self.q, self.option_type,
                                       self.n_simulations, self.time_steps,
                                       self.averaging_type, self.seed)
            V_later = pricer_later.price()
            theta = (V_later - V_now) / 365  # Daily theta
        else:
            theta = 0.0
        
        return theta
    
    def rho(self) -> float:
        """
        Calculate Rho using finite differences with Monte Carlo.
        
        Returns:
            Rho value (per 1% change in interest rate)
        """
        h = 0.01  # 1% change
        
        # Price at r + h
        pricer_up = AsianPricer(self.S, self.K, self.T, self.r + h,
                                self.sigma, self.q, self.option_type,
                                self.n_simulations, self.time_steps,
                                self.averaging_type, self.seed)
        V_up = pricer_up.price()
        
        # Price at r - h
        pricer_down = AsianPricer(self.S, self.K, self.T, max(self.r - h, 0),
                                  self.sigma, self.q, self.option_type,
                                  self.n_simulations, self.time_steps,
                                  self.averaging_type, self.seed)
        V_down = pricer_down.price()
        
        # Central difference (per 1% change)
        if self.r > h:
            rho = (V_up - V_down) / (2 * 100)
        else:
            rho = (V_up - self.price()) / 100
        
        return rho
