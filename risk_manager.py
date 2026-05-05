import logging
from datetime import date
from typing import Dict, Tuple
from utils import clamp, safe_divide
logger = logging.getLogger('TradingAgent')

class RiskManager:

    def __init__(self, config):
        self.max_drawdown_pct = config.get('MAX_DRAWDOWN_PCT', 0.1)
        self.max_risk_per_trade = config.get('MAX_RISK_PER_TRADE', 0.02)
        self.max_open_positions = config.get('MAX_OPEN_POSITIONS', 5)
        self.daily_loss_limit_pct = config.get('DAILY_LOSS_LIMIT_PCT', 0.03)
        self.atr_volatility_scale = config.get('ATR_VOLATILITY_SCALE', True)
        self.initial_capital = config.get('INITIAL_CAPITAL', 100000)
        self.peak_value = self.initial_capital
        self.current_value = self.initial_capital
        self.day_start_value = self.initial_capital
        self.current_date = date.today()
        self.open_positions_count = 0
        self.halt_trading = False
        self.daily_halt = False
        self.trade_history = []
        self.win_count = 0
        self.loss_count = 0
        self.total_win_pnl = 0.0
        self.total_loss_pnl = 0.0
        self.baseline_atr = None
        logger.info(f'RiskManager initialized | MaxDD: {self.max_drawdown_pct:.0%} | MaxRisk: {self.max_risk_per_trade:.0%} | MaxPos: {self.max_open_positions} | DailyLimit: {self.daily_loss_limit_pct:.0%}')

    def check_trade_allowed(self, action, portfolio_state):
        if action == 'HOLD':
            return (True, 'HOLD — no trade')
        self.current_value = portfolio_state.get('portfolio_value', self.current_value)
        self.open_positions_count = portfolio_state.get('open_positions', 0)
        daily_pnl_pct = portfolio_state.get('daily_pnl_pct', 0.0)
        if self.halt_trading:
            return (False, f'CIRCUIT BREAKER: Trading halted (drawdown exceeded {self.max_drawdown_pct:.0%})')
        current_dd = self._current_drawdown()
        if current_dd >= self.max_drawdown_pct:
            self.halt_trading = True
            logger.critical(f'⛔ CIRCUIT BREAKER TRIGGERED: Drawdown {current_dd:.2%} >= {self.max_drawdown_pct:.0%}')
            return (False, f'CIRCUIT BREAKER: Drawdown {current_dd:.2%} exceeded limit')
        if self.daily_halt:
            return (False, f'DAILY HALT: Trading stopped (daily loss exceeded {self.daily_loss_limit_pct:.0%})')
        if abs(daily_pnl_pct) > 0 and daily_pnl_pct <= -self.daily_loss_limit_pct:
            self.daily_halt = True
            logger.warning(f'⚠ DAILY HALT: PnL {daily_pnl_pct:.2%} exceeded -{self.daily_loss_limit_pct:.0%} limit')
            return (False, f'DAILY HALT: Daily PnL {daily_pnl_pct:.2%} below limit')
        if action == 'BUY' and self.open_positions_count >= self.max_open_positions:
            return (False, f'MAX POSITIONS: {self.open_positions_count}/{self.max_open_positions} positions open')
        return (True, 'Trade allowed')

    def calculate_position_size(self, symbol, price, atr, portfolio_value):
        if price <= 0 or portfolio_value <= 0:
            return 0
        kelly_f = self._kelly_fraction()
        max_risk_dollars = portfolio_value * min(kelly_f, self.max_risk_per_trade)
        if self.atr_volatility_scale and atr > 0 and (self.baseline_atr is not None):
            vol_scale = safe_divide(self.baseline_atr, atr, default=1.0)
            vol_scale = clamp(vol_scale, 0.25, 2.0)
        else:
            vol_scale = 1.0
        risk_per_share = max(atr * 2, price * 0.02)
        shares = int(max_risk_dollars * vol_scale / risk_per_share)
        max_affordable = int(portfolio_value * 0.2 / price)
        shares = min(shares, max_affordable)
        shares = max(shares, 0)
        logger.debug(f'Position size {symbol}: kelly={kelly_f:.3f}, risk=${max_risk_dollars:.0f}, vol_scale={vol_scale:.2f}, shares={shares}')
        return shares

    def _kelly_fraction(self):
        total_trades = self.win_count + self.loss_count
        if total_trades < 10:
            return self.max_risk_per_trade * 0.5
        win_rate = safe_divide(self.win_count, total_trades, 0.5)
        avg_win = safe_divide(self.total_win_pnl, max(self.win_count, 1), 1.0)
        avg_loss = safe_divide(abs(self.total_loss_pnl), max(self.loss_count, 1), 1.0)
        if avg_win <= 0:
            return self.max_risk_per_trade * 0.25
        kelly = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win
        kelly = kelly * 0.5
        return clamp(kelly, 0.001, self.max_risk_per_trade)

    def update(self, portfolio_value, daily_pnl=0.0):
        self.current_value = portfolio_value
        if portfolio_value > self.peak_value:
            self.peak_value = portfolio_value
        today = date.today()
        if today != self.current_date:
            self.reset_daily()
            self.current_date = today

    def record_trade(self, pnl):
        self.trade_history.append(pnl)
        if pnl > 0:
            self.win_count += 1
            self.total_win_pnl += pnl
        elif pnl < 0:
            self.loss_count += 1
            self.total_loss_pnl += pnl

    def set_baseline_atr(self, atr):
        self.baseline_atr = atr
        logger.info(f'Baseline ATR set: {atr:.4f}')

    def reset_daily(self):
        self.daily_halt = False
        self.day_start_value = self.current_value
        logger.info('Daily risk counters reset')

    def reset_circuit_breaker(self):
        self.halt_trading = False
        self.peak_value = self.current_value
        logger.warning('⚠ Circuit breaker manually reset')

    def _current_drawdown(self):
        if self.peak_value <= 0:
            return 0.0
        return (self.peak_value - self.current_value) / self.peak_value

    def get_status(self):
        total_trades = self.win_count + self.loss_count
        return {'portfolio_value': self.current_value, 'peak_value': self.peak_value, 'drawdown_pct': self._current_drawdown(), 'halt_trading': self.halt_trading, 'daily_halt': self.daily_halt, 'open_positions': self.open_positions_count, 'win_rate': safe_divide(self.win_count, total_trades, 0.0), 'total_trades': total_trades, 'kelly_fraction': self._kelly_fraction(), 'baseline_atr': self.baseline_atr}
if __name__ == '__main__':
    from utils import setup_logging
    setup_logging()
    rm = RiskManager({'MAX_DRAWDOWN_PCT': 0.1, 'MAX_RISK_PER_TRADE': 0.02, 'MAX_OPEN_POSITIONS': 5, 'DAILY_LOSS_LIMIT_PCT': 0.03, 'INITIAL_CAPITAL': 100000})
    ok, reason = rm.check_trade_allowed('BUY', {'portfolio_value': 100000, 'open_positions': 0, 'daily_pnl': 0, 'daily_pnl_pct': 0})
    print(f'✓ BUY allowed: {ok} — {reason}')
    ok, reason = rm.check_trade_allowed('BUY', {'portfolio_value': 100000, 'open_positions': 5, 'daily_pnl': 0, 'daily_pnl_pct': 0})
    print(f'✓ BUY blocked (max pos): {ok} — {reason}')
    rm.peak_value = 100000
    ok, reason = rm.check_trade_allowed('BUY', {'portfolio_value': 89000, 'open_positions': 0, 'daily_pnl': -11000, 'daily_pnl_pct': -0.11})
    print(f'✓ BUY blocked (drawdown): {ok} — {reason}')
    rm2 = RiskManager({'INITIAL_CAPITAL': 100000, 'MAX_RISK_PER_TRADE': 0.02})
    rm2.set_baseline_atr(2.0)
    shares = rm2.calculate_position_size('AAPL', 150.0, 2.0, 100000)
    print(f'✓ Position size: {shares} shares of AAPL @ $150')
    print(f'✓ Risk status: {rm.get_status()}')