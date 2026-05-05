import logging
from datetime import datetime
from typing import Dict, List
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from utils import safe_divide
logger = logging.getLogger('TradingAgent')
console = Console()

class Dashboard:

    def __init__(self, config):
        self.config = config
        self.refresh_interval = config.get('DASHBOARD_REFRESH_SEC', 5)
        self.portfolio_value = config.get('INITIAL_CAPITAL', 100000)
        self.initial_capital = config.get('INITIAL_CAPITAL', 100000)
        self.daily_pnl = 0.0
        self.daily_pnl_pct = 0.0
        self.win_rate = 0.0
        self.total_trades = 0
        self.open_positions = []
        self.recent_trades = []
        self.risk_status = {}

    def update(self, portfolio_value, daily_pnl, daily_pnl_pct, win_rate, total_trades, open_positions, recent_trades, risk_status):
        self.portfolio_value = portfolio_value
        self.daily_pnl = daily_pnl
        self.daily_pnl_pct = daily_pnl_pct
        self.win_rate = win_rate
        self.total_trades = total_trades
        self.open_positions = open_positions
        self.recent_trades = recent_trades[-5:]
        self.risk_status = risk_status

    def _build_header(self):
        total_pnl = self.portfolio_value - self.initial_capital
        total_pnl_pct = safe_divide(total_pnl, self.initial_capital) * 100
        pv_color = 'green' if total_pnl >= 0 else 'red'
        dp_color = 'green' if self.daily_pnl >= 0 else 'red'
        sign_t = '+' if total_pnl >= 0 else ''
        sign_d = '+' if self.daily_pnl >= 0 else ''
        text = Text()
        text.append('  Portfolio Value: ', style='bold white')
        text.append(f'${self.portfolio_value:,.2f}', style=f'bold {pv_color}')
        text.append(f'  ({sign_t}{total_pnl_pct:.2f}%)\n', style=pv_color)
        text.append("  Today's PnL:    ", style='bold white')
        text.append(f'{sign_d}${self.daily_pnl:,.2f}', style=f'bold {dp_color}')
        text.append(f'  ({sign_d}{self.daily_pnl_pct:.2f}%)\n', style=dp_color)
        text.append('  Win Rate:       ', style='bold white')
        text.append(f'{self.win_rate:.1f}%', style='cyan')
        text.append('  |  Total Trades: ', style='white')
        text.append(f'{self.total_trades}', style='cyan')
        text.append('  |  Open: ', style='white')
        text.append(f"{len(self.open_positions)}/{self.config.get('MAX_OPEN_POSITIONS', 5)}", style='yellow')
        return Panel(text, title='🤖 AI TRADING AGENT', border_style='bright_blue')

    def _build_positions_table(self):
        table = Table(show_header=True, header_style='bold cyan', expand=True, show_lines=False)
        table.add_column('Symbol', style='bold', width=8)
        table.add_column('Qty', justify='right', width=6)
        table.add_column('Entry $', justify='right', width=10)
        table.add_column('Current $', justify='right', width=10)
        table.add_column('PnL', justify='right', width=12)
        if self.open_positions:
            for pos in self.open_positions:
                pnl = pos.get('unrealized_pnl', 0)
                pnl_style = 'green' if pnl >= 0 else 'red'
                sign = '+' if pnl >= 0 else ''
                table.add_row(pos.get('symbol', ''), str(pos.get('qty', 0)), f"${pos.get('avg_entry', 0):.2f}", f"${pos.get('current_price', 0):.2f}", Text(f'{sign}${pnl:,.2f}', style=pnl_style))
        else:
            table.add_row('—', '—', '—', '—', Text('No positions', style='dim'))
        return Panel(table, title='📊 Open Positions', border_style='cyan')

    def _build_trades_table(self):
        table = Table(show_header=True, header_style='bold magenta', expand=True, show_lines=False)
        table.add_column('Time', width=10)
        table.add_column('Symbol', width=8)
        table.add_column('Side', width=6)
        table.add_column('Qty', justify='right', width=6)
        table.add_column('Reason', width=20)
        if self.recent_trades:
            for trade in reversed(self.recent_trades):
                side = trade.get('action', '')
                side_style = 'green' if side == 'BUY' else 'red' if side == 'SELL' else 'white'
                ts = trade.get('timestamp', '')
                if isinstance(ts, str) and len(ts) > 10:
                    ts = ts[11:19]
                table.add_row(str(ts)[:8], trade.get('symbol', ''), Text(side, style=side_style), str(trade.get('qty', 0)), trade.get('reason', '')[:20])
        else:
            table.add_row('—', '—', '—', '—', Text('No trades yet', style='dim'))
        return Panel(table, title='📋 Last 5 Trades', border_style='magenta')

    def _build_risk_panel(self):
        dd = self.risk_status.get('drawdown_pct', 0)
        halt = self.risk_status.get('halt_trading', False)
        daily_halt = self.risk_status.get('daily_halt', False)
        if halt:
            status = '⛔ HALTED (Circuit Breaker)'
            style = 'bold red'
        elif daily_halt:
            status = '⚠ DAILY HALT'
            style = 'bold yellow'
        elif dd > 0.05:
            status = '⚠ ELEVATED RISK'
            style = 'yellow'
        else:
            status = '✅ NORMAL'
            style = 'green'
        text = Text()
        text.append('  Status: ', style='white')
        text.append(status, style=style)
        text.append('  |  Drawdown: ', style='white')
        dd_color = 'green' if dd < 0.05 else 'yellow' if dd < 0.08 else 'red'
        text.append(f'{dd:.2%}', style=dd_color)
        text.append('  |  Kelly: ', style='white')
        text.append(f"{self.risk_status.get('kelly_fraction', 0):.3f}", style='cyan')
        return Panel(text, title='⚠ Risk Management', border_style='yellow')

    def render(self):
        layout = Layout()
        layout.split_column(Layout(self._build_header(), name='header', size=6), Layout(name='middle', size=12), Layout(self._build_risk_panel(), name='footer', size=3))
        layout['middle'].split_row(Layout(self._build_positions_table(), name='positions'), Layout(self._build_trades_table(), name='trades'))
        return layout

    def display_once(self):
        console.clear()
        console.print(self.render())
        ts = datetime.now().strftime('%H:%M:%S')
        console.print(f'  [dim]Last updated: {ts}[/dim]')

    def run_live(self, update_callback=None):
        import time
        with Live(self.render(), console=console, refresh_per_second=1, screen=True) as live:
            try:
                while True:
                    if update_callback:
                        update_callback(self)
                    live.update(self.render())
                    time.sleep(self.refresh_interval)
            except KeyboardInterrupt:
                logger.info('Dashboard stopped by user')
if __name__ == '__main__':
    config = {'INITIAL_CAPITAL': 100000, 'MAX_OPEN_POSITIONS': 5, 'DASHBOARD_REFRESH_SEC': 2}
    dash = Dashboard(config)
    dash.update(portfolio_value=102340.56, daily_pnl=1234.0, daily_pnl_pct=1.22, win_rate=62.5, total_trades=24, open_positions=[{'symbol': 'AAPL', 'qty': 12, 'avg_entry': 172.5, 'current_price': 175.3, 'unrealized_pnl': 33.6}, {'symbol': 'MSFT', 'qty': 8, 'avg_entry': 415.0, 'current_price': 412.2, 'unrealized_pnl': -22.4}, {'symbol': 'TSLA', 'qty': 5, 'avg_entry': 245.0, 'current_price': 252.8, 'unrealized_pnl': 39.0}], recent_trades=[{'timestamp': '14:30:01', 'symbol': 'AAPL', 'action': 'BUY', 'qty': 12, 'reason': 'RL+LSTM signal'}, {'timestamp': '14:15:00', 'symbol': 'MSFT', 'action': 'SELL', 'qty': 8, 'reason': 'Stop loss'}, {'timestamp': '13:45:22', 'symbol': 'GOOGL', 'action': 'BUY', 'qty': 6, 'reason': 'Strong composite'}, {'timestamp': '11:30:15', 'symbol': 'AMZN', 'action': 'SELL', 'qty': 4, 'reason': 'Take profit'}, {'timestamp': '10:00:00', 'symbol': 'TSLA', 'action': 'BUY', 'qty': 5, 'reason': 'Sentiment surge'}], risk_status={'drawdown_pct': 0.012, 'halt_trading': False, 'daily_halt': False, 'kelly_fraction': 0.015})
    dash.display_once()
    print('\n✓ Dashboard rendered successfully')