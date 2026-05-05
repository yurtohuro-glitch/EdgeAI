import logging
from typing import Dict, Optional, Tuple
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from risk_manager import RiskManager
logger = logging.getLogger('TradingAgent')
HOLD = 0
BUY = 1
SELL = 2
ACTION_NAMES = {HOLD: 'HOLD', BUY: 'BUY', SELL: 'SELL'}

class TradingEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self, config, data=None, prices=None, feature_names=None):
        super().__init__()
        self.config = config
        self.initial_capital = config.get('INITIAL_CAPITAL', 100000)
        self._data = data
        self._prices = prices
        self.feature_names = feature_names or []
        n_features = data.shape[1] if data is not None else 50
        self.n_obs = n_features + 3
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.n_obs,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)
        self.risk_manager = RiskManager(config)
        self.current_step = 0
        self.cash = self.initial_capital
        self.shares_held = 0
        self.avg_entry_price = 0.0
        self.portfolio_value = self.initial_capital
        self.peak_value = self.initial_capital
        self.returns_history = []
        self.trade_log = []

    def set_data(self, data, prices, feature_names=None):
        self._data = data
        self._prices = prices
        self.feature_names = feature_names or []
        n_features = data.shape[1]
        self.n_obs = n_features + 3
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.n_obs,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self._data is None or self._prices is None:
            raise ValueError('Data not set. Call set_data() or pass data to __init__.')
        self.current_step = 0
        self.cash = self.initial_capital
        self.shares_held = 0
        self.avg_entry_price = 0.0
        self.portfolio_value = self.initial_capital
        self.peak_value = self.initial_capital
        self.returns_history = []
        self.trade_log = []
        self.risk_manager = RiskManager(self.config)
        obs = self._get_observation()
        info = {'portfolio_value': self.portfolio_value}
        return (obs, info)

    def step(self, action):
        current_price = self._prices[self.current_step]
        prev_portfolio = self.portfolio_value
        action_str = ACTION_NAMES[action]
        allowed, reason = self.risk_manager.check_trade_allowed(action_str, {'portfolio_value': self.portfolio_value, 'open_positions': 1 if self.shares_held > 0 else 0, 'daily_pnl': self.portfolio_value - self.initial_capital, 'daily_pnl_pct': (self.portfolio_value - self.initial_capital) / self.initial_capital})
        if allowed:
            if action == BUY and self.shares_held == 0:
                shares = self.risk_manager.calculate_position_size('ENV', current_price, current_price * 0.02, self.portfolio_value)
                if shares > 0:
                    cost = shares * current_price
                    if cost <= self.cash:
                        self.shares_held = shares
                        self.avg_entry_price = current_price
                        self.cash -= cost
            elif action == SELL and self.shares_held > 0:
                proceeds = self.shares_held * current_price
                pnl = proceeds - self.shares_held * self.avg_entry_price
                self.cash += proceeds
                self.risk_manager.record_trade(pnl)
                self.trade_log.append({'step': self.current_step, 'action': 'SELL', 'price': current_price, 'pnl': pnl})
                self.shares_held = 0
                self.avg_entry_price = 0.0
        self.portfolio_value = self.cash + self.shares_held * current_price
        self.peak_value = max(self.peak_value, self.portfolio_value)
        self.risk_manager.update(self.portfolio_value)
        reward = self._calculate_reward(prev_portfolio)
        self.returns_history.append(reward)
        self.current_step += 1
        terminated = self.current_step >= len(self._data) - 1
        truncated = self.risk_manager.halt_trading
        obs = self._get_observation()
        info = {'portfolio_value': self.portfolio_value, 'cash': self.cash, 'shares_held': self.shares_held, 'drawdown': self.risk_manager._current_drawdown(), 'action_taken': action_str, 'allowed': allowed, 'reason': reason}
        return (obs, reward, terminated, truncated, info)

    def _get_observation(self):
        if self.current_step >= len(self._data):
            self.current_step = len(self._data) - 1
        features = self._data[self.current_step].copy()
        current_price = self._prices[self.current_step]
        cash_ratio = self.cash / max(self.portfolio_value, 1)
        position_value = self.shares_held * current_price
        position_ratio = position_value / max(self.portfolio_value, 1)
        unrealized_pnl = 0.0
        if self.shares_held > 0 and self.avg_entry_price > 0:
            unrealized_pnl = (current_price - self.avg_entry_price) / self.avg_entry_price
        portfolio_features = np.array([cash_ratio, position_ratio, unrealized_pnl])
        obs = np.concatenate([features, portfolio_features]).astype(np.float32)
        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        return obs

    def _calculate_reward(self, prev_portfolio):
        if prev_portfolio <= 0:
            return 0.0
        log_return = np.log(max(self.portfolio_value, 1) / max(prev_portfolio, 1))
        drawdown = self.risk_manager._current_drawdown()
        dd_penalty = 0.0
        if drawdown > 0.02:
            dd_penalty = drawdown * 5.0
        if len(self.returns_history) > 10:
            returns_std = np.std(self.returns_history[-20:])
            if returns_std > 0:
                sharpe_scale = 1.0 / (1.0 + returns_std * 10)
            else:
                sharpe_scale = 1.0
        else:
            sharpe_scale = 1.0
        reward = log_return * 100 * sharpe_scale - dd_penalty
        return float(reward)

    def render(self, mode='human'):
        dd = self.risk_manager._current_drawdown()
        print(f'Step {self.current_step:4d} | Value: ${self.portfolio_value:,.0f} | Cash: ${self.cash:,.0f} | Shares: {self.shares_held} | DD: {dd:.2%}')
if __name__ == '__main__':
    from gymnasium.utils.env_checker import check_env
    np.random.seed(42)
    n_steps = 500
    n_features = 20
    data = np.random.randn(n_steps, n_features).astype(np.float32)
    prices = (150 + np.random.randn(n_steps).cumsum() * 0.5).astype(np.float32)
    prices = np.maximum(prices, 1.0)
    config = {'INITIAL_CAPITAL': 100000, 'MAX_DRAWDOWN_PCT': 0.1, 'MAX_RISK_PER_TRADE': 0.02, 'MAX_OPEN_POSITIONS': 5, 'DAILY_LOSS_LIMIT_PCT': 0.03}
    env = TradingEnv(config, data=data, prices=prices)
    check_env(env, warn=True, skip_render_check=True)
    print('✓ Gymnasium environment check passed!')
    obs, info = env.reset()
    total_reward = 0
    for _ in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    print(f"✓ Episode: reward={total_reward:.2f}, final_value=${info['portfolio_value']:,.0f}")