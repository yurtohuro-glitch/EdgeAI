import csv
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional
import pytz
from utils import retry_with_backoff, setup_logging
logger = logging.getLogger('TradingAgent')
ACTION_MAP = {0: 'HOLD', 1: 'BUY', 2: 'SELL'}

class Executor:

    def __init__(self, config):
        self.config = config
        self.api_key = config.get('ALPACA_API_KEY', '')
        self.secret_key = config.get('ALPACA_SECRET_KEY', '')
        self.paper = config.get('PAPER_TRADING', True)
        self.live_enabled = config.get('LIVE_TRADING_ENABLED', False)
        self.trade_log_path = config.get('TRADE_LOG_CSV', 'trade_log.csv')
        self.daily_summary_path = config.get('DAILY_SUMMARY_CSV', 'daily_summary.csv')
        if not self.paper and (not self.live_enabled):
            raise RuntimeError('SAFETY BLOCK: Cannot use live trading without explicitly setting LIVE_TRADING_ENABLED=True in config. This is intentional.')
        self.client = None
        if self.api_key and self.secret_key:
            from alpaca.trading.client import TradingClient
            self.client = TradingClient(api_key=self.api_key, secret_key=self.secret_key, paper=self.paper)
            logger.info(f'Executor initialized | Paper: {self.paper}')
        else:
            logger.warning('No API keys — Executor in dry-run mode (no orders)')
        self._init_trade_log()
        self.trades_today = []
        self.current_date = datetime.now(pytz.timezone('America/New_York')).date()

    def _init_trade_log(self):
        if not os.path.exists(self.trade_log_path):
            with open(self.trade_log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['timestamp', 'symbol', 'action', 'qty', 'price', 'order_type', 'signal_score', 'sentiment', 'rl_action', 'lstm_prob', 'confidence', 'reason', 'order_id', 'status'])

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def place_market_order(self, symbol, qty, side):
        if qty <= 0:
            logger.warning(f'Skipping order: qty={qty} for {symbol}')
            return None
        if self.client is None:
            logger.info(f'[DRY-RUN] Market {side.upper()} {qty} {symbol}')
            return {'id': 'dry-run', 'status': 'simulated', 'symbol': symbol, 'qty': qty, 'side': side}
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest
        order_side = OrderSide.BUY if side.lower() == 'buy' else OrderSide.SELL
        request = MarketOrderRequest(symbol=symbol, qty=qty, side=order_side, time_in_force=TimeInForce.DAY)
        order = self.client.submit_order(order_data=request)
        logger.info(f'Order submitted: {side.upper()} {qty} {symbol} | ID: {order.id}')
        return {'id': str(order.id), 'status': str(order.status), 'symbol': symbol, 'qty': qty, 'side': side}

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def place_limit_order(self, symbol, qty, side, limit_price):
        if qty <= 0 or limit_price <= 0:
            return None
        if self.client is None:
            logger.info(f'[DRY-RUN] Limit {side.upper()} {qty} {symbol} @ ${limit_price}')
            return {'id': 'dry-run', 'status': 'simulated', 'symbol': symbol, 'qty': qty, 'side': side, 'limit_price': limit_price}
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest
        order_side = OrderSide.BUY if side.lower() == 'buy' else OrderSide.SELL
        request = LimitOrderRequest(symbol=symbol, qty=qty, side=order_side, time_in_force=TimeInForce.DAY, limit_price=limit_price)
        order = self.client.submit_order(order_data=request)
        logger.info(f'Limit order: {side.upper()} {qty} {symbol} @ ${limit_price} | ID: {order.id}')
        return {'id': str(order.id), 'status': str(order.status), 'symbol': symbol, 'qty': qty, 'side': side}

    def get_positions(self):
        if self.client is None:
            return []
        try:
            positions = self.client.get_all_positions()
            return [{'symbol': p.symbol, 'qty': int(p.qty), 'avg_entry': float(p.avg_entry_price), 'current_price': float(p.current_price), 'unrealized_pnl': float(p.unrealized_pl), 'side': p.side} for p in positions]
        except Exception as e:
            logger.error(f'Failed to get positions: {e}')
            return []

    def get_account(self):
        if self.client is None:
            return {'equity': 0, 'buying_power': 0, 'cash': 0}
        try:
            acct = self.client.get_account()
            return {'equity': float(acct.equity), 'buying_power': float(acct.buying_power), 'cash': float(acct.cash), 'portfolio_value': float(acct.portfolio_value)}
        except Exception as e:
            logger.error(f'Failed to get account: {e}')
            return {'equity': 0, 'buying_power': 0, 'cash': 0}

    def cancel_all_orders(self):
        if self.client is None:
            return
        try:
            self.client.cancel_orders()
            logger.warning('⚠ All open orders cancelled (circuit breaker)')
        except Exception as e:
            logger.error(f'Failed to cancel orders: {e}')

    def log_trade(self, trade_data):
        timestamp = datetime.now(pytz.timezone('America/New_York')).isoformat()
        row = [timestamp, trade_data.get('symbol', ''), trade_data.get('action', ''), trade_data.get('qty', 0), trade_data.get('price', 0), trade_data.get('order_type', 'market'), trade_data.get('signal_score', 0), trade_data.get('sentiment', 0), trade_data.get('rl_action', ''), trade_data.get('lstm_prob', 0), trade_data.get('confidence', 0), trade_data.get('reason', ''), trade_data.get('order_id', ''), trade_data.get('status', '')]
        with open(self.trade_log_path, 'a', newline='') as f:
            csv.writer(f).writerow(row)
        self.trades_today.append(trade_data)
        logger.info(f"Trade logged: {trade_data.get('action')} {trade_data.get('qty')} {trade_data.get('symbol')}")

    def daily_summary(self, portfolio_value, start_value):
        daily_pnl = portfolio_value - start_value
        daily_pnl_pct = daily_pnl / start_value * 100 if start_value > 0 else 0
        n_trades = len(self.trades_today)
        n_buys = sum((1 for t in self.trades_today if t.get('action') == 'BUY'))
        n_sells = sum((1 for t in self.trades_today if t.get('action') == 'SELL'))
        summary = {'date': self.current_date.isoformat(), 'portfolio_value': portfolio_value, 'daily_pnl': daily_pnl, 'daily_pnl_pct': daily_pnl_pct, 'total_trades': n_trades, 'buys': n_buys, 'sells': n_sells}
        file_exists = os.path.exists(self.daily_summary_path)
        with open(self.daily_summary_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=summary.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(summary)
        sign = '+' if daily_pnl >= 0 else ''
        print(f"\n{'=' * 50}")
        print(f'  DAILY SUMMARY — {self.current_date}')
        print(f"{'=' * 50}")
        print(f'  Portfolio Value: ${portfolio_value:,.2f}')
        print(f'  Daily PnL:      {sign}${daily_pnl:,.2f} ({sign}{daily_pnl_pct:.2f}%)')
        print(f'  Trades:         {n_trades} ({n_buys} buys, {n_sells} sells)')
        print(f"{'=' * 50}\n")
        self.trades_today = []
        self.current_date = datetime.now(pytz.timezone('America/New_York')).date()
        return summary
if __name__ == '__main__':
    setup_logging()
    config = {'PAPER_TRADING': True, 'TRADE_LOG_CSV': 'test_trades.csv', 'DAILY_SUMMARY_CSV': 'test_summary.csv'}
    executor = Executor(config)
    result = executor.place_market_order('AAPL', 10, 'buy')
    print(f'✓ Dry-run order: {result}')
    executor.log_trade({'symbol': 'AAPL', 'action': 'BUY', 'qty': 10, 'price': 150.0, 'signal_score': 0.45, 'sentiment': 0.2, 'rl_action': 'BUY', 'lstm_prob': 0.65, 'confidence': 0.7, 'reason': 'Strong buy signal', 'order_id': 'dry-run', 'status': 'simulated'})
    print('✓ Trade logged')
    summary = executor.daily_summary(101000, 100000)
    print(f'✓ Summary: {summary}')
    for f in ['test_trades.csv', 'test_summary.csv']:
        if os.path.exists(f):
            os.remove(f)