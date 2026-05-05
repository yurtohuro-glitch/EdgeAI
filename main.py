import argparse
import logging
import os
import sys
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
import time
from datetime import datetime
import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from backtester import Backtester
from config import CONFIG
from dashboard import Dashboard
from data_fetcher import DataFetcher
from executor import Executor
from feature_engineer import FeatureEngineer
from risk_manager import RiskManager
from utils import is_market_open, setup_logging
console = Console()
logger = logging.getLogger('TradingAgent')

def _safe(val, fmt='.2f', suffix=''):
    if val is None or not np.isfinite(val):
        return 'N/A'
    return f'{val:{fmt}}{suffix}'

def _color_val(val, good_above=0):
    if val is None or not np.isfinite(val):
        return 'dim'
    return 'green' if val >= good_above else 'red'

def _print_banner(mode, config):
    mode_labels = {'backtest': 'BACKTEST MODE - Simulate past performance', 'train': 'TRAINING MODE - Teaching the AI', 'trade': 'PAPER TRADING - Real orders, fake money', 'live': 'LIVE TRADING - Real orders, REAL money'}
    label = mode_labels.get(mode, mode.upper())
    symbols = config.get('SYMBOLS', [])
    info = Text()
    info.append(f'  Mode:     {label}\n', style='bold white')
    info.append(f"  Symbols:  {', '.join(symbols)}\n", style='cyan')
    info.append(f"  Capital:  ${config.get('INITIAL_CAPITAL', 100000):,.0f}\n", style='white')
    if mode in ('trade', 'live'):
        auto = config.get('AUTOPILOT', False)
        info.append('  Control:  ', style='white')
        if auto:
            info.append('AUTOPILOT ', style='bold green')
            info.append('(AI trades automatically)\n', style='dim')
        else:
            info.append('MANUAL ', style='bold yellow')
            info.append('(you approve each trade)\n', style='dim')
    console.print(Panel(info, title='AI Trading Agent', border_style='bright_blue'))

def _print_backtest_results(all_results):
    table = Table(title='Backtest Results', show_header=True, header_style='bold cyan', border_style='bright_blue', show_lines=True, expand=False, pad_edge=True)
    table.add_column('Stock', style='bold white', width=8)
    table.add_column('Return', justify='right', width=10)
    table.add_column('Sharpe', justify='right', width=8)
    table.add_column('Max DD', justify='right', width=9)
    table.add_column('Win %', justify='right', width=8)
    table.add_column('Trades', justify='right', width=8)
    table.add_column('Verdict', justify='center', width=10)
    for sym, m in all_results.items():
        ret = m.get('total_return_pct', 0)
        sharpe = m.get('sharpe_ratio', 0)
        mdd = m.get('max_drawdown_pct', 0)
        wr = m.get('win_rate_pct', 0)
        trades = m.get('total_trades', 0)
        if np.isfinite(ret) and ret > 10 and np.isfinite(sharpe) and (sharpe > 1):
            verdict = 'Strong'
            verdict_style = 'bold green'
        elif np.isfinite(ret) and ret > 0:
            verdict = 'OK'
            verdict_style = 'yellow'
        else:
            verdict = 'Weak'
            verdict_style = 'bold red'
        ret_sign = '+' if np.isfinite(ret) and ret > 0 else ''
        table.add_row(sym, Text(f"{ret_sign}{_safe(ret, '.1f')}%", style=_color_val(ret)), Text(_safe(sharpe, '.2f'), style=_color_val(sharpe, 1.0)), Text(f"{_safe(abs(mdd) if np.isfinite(mdd) else mdd, '.1f')}%", style=_color_val(-abs(mdd) if np.isfinite(mdd) else 0, -20)), Text(f"{_safe(wr, '.0f')}%", style=_color_val(wr, 50)), str(trades), Text(verdict, style=verdict_style))
    console.print()
    console.print(table)
    avg_ret = np.mean([m.get('total_return_pct', 0) for m in all_results.values()])
    avg_sharpe = np.mean([m.get('sharpe_ratio', 0) for m in all_results.values()])
    best = max(all_results.items(), key=lambda x: x[1].get('total_return_pct', 0))
    worst = min(all_results.items(), key=lambda x: x[1].get('total_return_pct', 0))
    summary = Text()
    summary.append('\n  Average Return:  ', style='white')
    summary.append(f"{_safe(avg_ret, '+.1f')}%", style=_color_val(avg_ret))
    summary.append('  |  Avg Sharpe:  ', style='white')
    summary.append(f"{_safe(avg_sharpe, '.2f')}", style=_color_val(avg_sharpe, 1.0))
    summary.append(f'\n  Best:  {best[0]} ', style='white')
    summary.append(f"({_safe(best[1].get('total_return_pct', 0), '+.1f')}%)", style='green')
    summary.append(f'  |  Worst:  {worst[0]} ', style='white')
    summary.append(f"({_safe(worst[1].get('total_return_pct', 0), '+.1f')}%)", style='red')
    console.print(Panel(summary, title='Summary', border_style='bright_blue'))
    guide = Text()
    guide.append('\n  What do these numbers mean?\n\n', style='bold white')
    guide.append('  Return    ', style='bold cyan')
    guide.append('- How much money you would have gained or lost (higher is better)\n', style='dim')
    guide.append('  Sharpe    ', style='bold cyan')
    guide.append('- Risk-adjusted return. Above 1.0 is good, above 2.0 is great\n', style='dim')
    guide.append('  Max DD    ', style='bold cyan')
    guide.append('- Biggest dip from peak (lower is safer)\n', style='dim')
    guide.append('  Win %     ', style='bold cyan')
    guide.append('- How often trades made money (above 50% is good)\n', style='dim')
    guide.append('  Trades    ', style='bold cyan')
    guide.append('- Total buy and sell actions the AI took\n', style='dim')
    console.print(Panel(guide, title='Beginner Guide', border_style='dim'))

def _generate_synthetic_data(symbol='SYN', n_bars=2000):
    np.random.seed(hash(symbol) % 2 ** 31)
    dates = pd.date_range('2022-01-01', periods=n_bars, freq='h', tz='America/New_York')
    dt = 1 / 252 / 6.5
    mu, sigma = (0.08, 0.25)
    returns = np.random.normal(mu * dt, sigma * np.sqrt(dt), n_bars)
    price = 150 * np.exp(np.cumsum(returns))
    df = pd.DataFrame({'open': price * (1 + np.random.randn(n_bars) * 0.001), 'high': price * (1 + abs(np.random.randn(n_bars)) * 0.003), 'low': price * (1 - abs(np.random.randn(n_bars)) * 0.003), 'close': price, 'volume': np.random.randint(500000, 5000000, n_bars)}, index=dates)
    df['sentiment'] = np.random.uniform(-0.15, 0.15, n_bars)
    return df

def run_backtest(config):
    logging.getLogger('TradingAgent').setLevel(logging.WARNING)
    fetcher = DataFetcher(config)
    bt = Backtester(config)
    symbols = config.get('SYMBOLS', ['AAPL'])
    all_results = {}
    _print_banner('backtest', config)
    console.print()
    with console.status('[bold cyan]Running backtest...', spinner='dots'):
        for symbol in symbols:
            console.print(f'  Backtesting [bold]{symbol}[/bold]...')
            try:
                if config.get('ALPACA_API_KEY'):
                    df = fetcher.get_market_data(symbol, include_sentiment=False)
                else:
                    df = _generate_synthetic_data(symbol)
                if df.empty:
                    console.print(f'  No data for {symbol}, skipping', style='yellow')
                    continue
                metrics = bt.full_backtest(df, symbol=symbol)
                all_results[symbol] = metrics
            except Exception as e:
                console.print(f'  {symbol} failed: {e}', style='red')
    logging.getLogger('TradingAgent').setLevel(logging.INFO)
    if all_results:
        _print_backtest_results(all_results)
    else:
        console.print('[bold red]No backtest results. Check API keys and data.[/bold red]')
    return all_results

def run_train(config):
    logging.getLogger('TradingAgent').setLevel(logging.WARNING)
    from agent import EnsembleAgent
    from trading_env import TradingEnv
    fetcher = DataFetcher(config)
    fe = FeatureEngineer(config)
    symbol = config.get('SYMBOLS', ['AAPL'])[0]
    _print_banner('train', config)
    console.print()
    with console.status(f'[bold cyan]Preparing training data for {symbol}...', spinner='dots'):
        if config.get('ALPACA_API_KEY'):
            df = fetcher.get_market_data(symbol, include_sentiment=False)
        else:
            df = _generate_synthetic_data(symbol, n_bars=2000)
        if df.empty:
            console.print('[bold red]No training data available[/bold red]')
            return
        engineered = fe.engineer(df)
        if engineered.empty:
            console.print('[bold red]Feature engineering produced empty result[/bold red]')
            return
        feature_cols = fe.get_feature_columns(engineered)
        features = engineered[feature_cols].values.astype(np.float32)
        prices = engineered['close'].values.astype(np.float32)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    console.print(f'  Training data: {features.shape[0]} samples, {features.shape[1]} features')
    env = TradingEnv(config, data=features, prices=prices, feature_names=feature_cols)
    agent = EnsembleAgent(config)
    with console.status('[bold cyan]Training AI models (this may take a while)...', spinner='dots'):
        agent.train(env, features, prices)
    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    agent.save(model_dir)
    info = Text()
    info.append('  Training complete!\n\n', style='bold green')
    info.append(f'  Models saved to: {model_dir}/\n', style='white')
    info.append(f'  Features:        {len(feature_cols)}\n', style='white')
    info.append(f'  Samples:         {len(features)}\n', style='white')
    console.print(Panel(info, title='Training Results', border_style='green'))
    logging.getLogger('TradingAgent').setLevel(logging.INFO)

def _run_scan_cycle(config, fetcher, fe, rm, executor, agent, symbols, seq_length, portfolio_value, positions, daily_pnl, daily_pnl_pct, is_autopilot, cycle_num):
    trades_executed = 0
    console.print(f'\n  [bold cyan]--- Scan #{cycle_num} ---[/bold cyan]')
    for symbol in symbols:
        try:
            console.print(f'  Analyzing [bold]{symbol}[/bold]...', style='dim')
            df = fetcher.fetch_latest_bars(symbol, n=100)
            if df.empty or len(df) < 50:
                console.print(f'    Not enough data for {symbol}, skipping', style='dim')
                continue
            df['sentiment'] = 0.0
            engineered = fe.engineer(df)
            if engineered.empty or len(engineered) < seq_length:
                continue
            feature_cols = fe.get_feature_columns(engineered)
            features = engineered[feature_cols].values.astype(np.float32)
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            observation = features[-1]
            sequence = features[-seq_length:] if len(features) >= seq_length else None
            action, confidence, reason = agent.get_action(observation, sequence)
            action_str = {0: 'HOLD', 1: 'BUY', 2: 'SELL'}.get(action, 'HOLD')
            current_price = float(engineered['close'].iloc[-1])
            if action_str == 'HOLD':
                console.print(f'    {symbol}: HOLD at ${current_price:.2f} (confidence {confidence * 100:.0f}%) - {reason}', style='dim')
                continue
            allowed, risk_reason = rm.check_trade_allowed(action_str, {'portfolio_value': portfolio_value, 'open_positions': len(positions), 'daily_pnl': daily_pnl, 'daily_pnl_pct': daily_pnl_pct})
            if not allowed:
                console.print(f'    {symbol}: {action_str} blocked by risk manager: {risk_reason}', style='yellow')
                continue
            atr = float(engineered['atr'].iloc[-1]) if 'atr' in engineered.columns else current_price * 0.02
            qty = rm.calculate_position_size(symbol, current_price, atr, portfolio_value)
            if qty <= 0:
                console.print(f'    {symbol}: Position size too small, skipping', style='dim')
                continue
            side = 'buy' if action_str == 'BUY' else 'sell'
            has_position = any((p['symbol'] == symbol for p in positions))
            if action_str == 'SELL' and (not has_position):
                console.print(f'    {symbol}: SELL signal but no position held, skipping', style='dim')
                continue
            label = 'BUY' if action_str == 'BUY' else 'SELL'
            conf_pct = f'{confidence * 100:.0f}%'
            total_cost = current_price * qty
            if not is_autopilot:
                trade_info = Text()
                trade_info.append(f'\n  {label}\n\n', style='bold')
                trade_info.append(f'  Stock:       {symbol}\n', style='bold white')
                trade_info.append(f'  Shares:      {qty}\n', style='white')
                trade_info.append(f'  Price:       ${current_price:.2f} per share\n', style='white')
                trade_info.append(f'  Total:       ${total_cost:,.2f}\n', style='bold white')
                trade_info.append(f'  Confidence:  {conf_pct}\n', style='cyan')
                trade_info.append(f'  Why:         {reason}\n', style='dim')
                if action_str == 'BUY':
                    trade_info.append(f'\n  This will spend ${total_cost:,.2f} to buy {qty} shares of {symbol}.\n', style='yellow')
                else:
                    trade_info.append(f'\n  This will sell {qty} shares of {symbol} for about ${total_cost:,.2f}.\n', style='yellow')
                console.print(Panel(trade_info, title='Trade Proposal', border_style='yellow'))
                try:
                    confirm = input(f'  Execute this {action_str}? (y/n): ').strip()
                except (EOFError, KeyboardInterrupt):
                    confirm = 'n'
                if confirm.lower() not in ['y', 'yes']:
                    console.print('  Skipped.\n', style='dim')
                    continue
            else:
                console.print(f'  {label}: {qty}x {symbol} at ${current_price:.2f} ({conf_pct} confidence)', style='bold')
            console.print(f'  Placing {action_str} order for {qty} shares of {symbol}...', style='bold green')
            order = executor.place_market_order(symbol, qty, side)
            if order:
                console.print(f"  Order placed! ID: {order.get('id', 'N/A')} | Status: {order.get('status', 'unknown')}", style='bold green')
            else:
                console.print('  Order failed.', style='bold red')
            composite = float(engineered['composite_signal'].iloc[-1]) if 'composite_signal' in engineered.columns else 0
            executor.log_trade({'symbol': symbol, 'action': action_str, 'qty': qty, 'price': current_price, 'signal_score': composite, 'sentiment': 0.0, 'rl_action': action_str, 'lstm_prob': 0.0, 'confidence': confidence, 'reason': reason, 'order_id': order.get('id', '') if order else '', 'status': order.get('status', '') if order else 'failed'})
            trades_executed += 1
        except Exception as e:
            console.print(f'    Error with {symbol}: {e}', style='red')
            logger.error(f'Error processing {symbol}: {e}')
    return trades_executed

def _confirm_live_trading():
    console.print(Panel('[bold red]WARNING: LIVE TRADING WITH REAL MONEY[/bold red]\n\n  You are about to enable live trading.\n  This means REAL orders will be placed with REAL money.\n  You can lose money. The AI is not perfect.\n\n  Make sure you understand the risks before continuing.\n  Start with small amounts. Monitor every trade.\n  Never invest money you cannot afford to lose.\n', title='RISK WARNING', border_style='red'))
    try:
        answer = input("  Type 'I UNDERSTAND THE RISK' to continue: ").strip()
    except (EOFError, KeyboardInterrupt):
        return False
    if answer != 'I UNDERSTAND THE RISK':
        console.print('  Live trading cancelled. Switching to paper trading.', style='yellow')
        return False
    try:
        answer2 = input('  Are you absolutely sure? (yes/no): ').strip()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer2.lower() == 'yes'

def _ask_autopilot(mode_label):
    console.print(Panel(f'[bold white]Autopilot Mode ({mode_label})[/bold white]\n\n  [bold green]Yes[/bold green] — The AI buys and sells automatically.\n           You sit back and watch. (Press Ctrl+C to stop)\n\n  [bold yellow]No[/bold yellow]  — The AI proposes trades, but YOU approve each one.\n           You stay in full control of every order.\n', title='Choose Control Mode', border_style='bright_blue'))
    try:
        answer = input('  Enable autopilot? (y/n): ').strip()
    except (EOFError, KeyboardInterrupt):
        answer = 'n'
    return answer.lower() in ['y', 'yes']

def run_trade(config, force_live=False):
    is_live = force_live or not config.get('PAPER_TRADING', True)
    if is_live:
        if not _confirm_live_trading():
            console.print('  Falling back to paper trading.\n', style='yellow')
            config['PAPER_TRADING'] = True
            config['LIVE_TRADING_ENABLED'] = False
            is_live = False
        else:
            config['PAPER_TRADING'] = False
            config['LIVE_TRADING_ENABLED'] = True
            console.print(Panel('  Live trading enabled. All orders use REAL money.\n  The AI will be extra cautious with position sizing.\n  Daily loss limit and circuit breakers are active.\n', title='LIVE MODE ACTIVE', border_style='red'))
    mode_label = 'Live Trade' if is_live else 'Paper Trade'
    config['AUTOPILOT'] = _ask_autopilot(mode_label)
    _print_banner('live' if is_live else 'trade', config)
    from agent import EnsembleAgent
    fetcher = DataFetcher(config)
    fe = FeatureEngineer(config)
    rm = RiskManager(config)
    executor = Executor(config)
    dash = Dashboard(config)
    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    agent = EnsembleAgent(config)
    feature_count = len(config.get('EMA_PERIODS', [9, 21, 50])) + 20
    try:
        agent.load(model_dir, input_size=feature_count)
        console.print('  AI models loaded from disk', style='green')
    except Exception:
        console.print('  No trained models found. Using untrained agent.', style='yellow')
        console.print('  Tip: Run python main.py --mode train first for better signals.', style='dim')
    symbols = config.get('SYMBOLS', ['AAPL'])
    seq_length = config.get('LSTM_SEQ_LENGTH', 20)
    is_autopilot = config.get('AUTOPILOT', False)
    account = executor.get_account()
    day_start_value = account.get('portfolio_value', account.get('equity', config.get('INITIAL_CAPITAL', 100000)))
    if day_start_value > 0:
        console.print(f'  Account equity: [bold]${day_start_value:,.2f}[/bold]', style='white')
    else:
        day_start_value = config.get('INITIAL_CAPITAL', 100000)
        console.print(f'  Using default capital: ${day_start_value:,.2f}', style='yellow')
    console.print()
    if is_autopilot:
        console.print(Panel('[bold green]AUTOPILOT ACTIVE[/bold green]\n  The AI will buy and sell stocks automatically.\n  It places REAL orders on your Alpaca paper account.\n  Press Ctrl+C to stop at any time.', border_style='green'))
    else:
        console.print(Panel('[bold yellow]MANUAL MODE[/bold yellow]\n  The AI analyzes stocks and proposes trades.\n  YOU decide yes or no for each buy or sell.\n  It places REAL orders on your Alpaca paper account.\n  Press Ctrl+C to stop at any time.', border_style='yellow'))
    scan_count = 0
    portfolio_value = day_start_value
    try:
        while True:
            if not is_market_open():
                from utils import get_next_market_open
                next_open = get_next_market_open()
                console.print(f"\n  Market is closed. Next open: [bold]{next_open.strftime('%A %I:%M %p ET')}[/bold]", style='yellow')
                try:
                    choice = input('  Run a scan anyway with latest available data? (y/n): ').strip()
                except (EOFError, KeyboardInterrupt):
                    choice = 'n'
                if choice.lower() in ['y', 'yes']:
                    scan_count += 1
                    positions = executor.get_positions()
                    _run_scan_cycle(config, fetcher, fe, rm, executor, agent, symbols, seq_length, day_start_value, positions, 0.0, 0.0, is_autopilot, scan_count)
                    console.print('\n  Note: Orders placed outside market hours will queue and execute at next market open.\n', style='dim')
                    try:
                        again = input('  Scan again? (y/n): ').strip()
                    except (EOFError, KeyboardInterrupt):
                        again = 'n'
                    if again.lower() in ['y', 'yes']:
                        continue
                    console.print('  Waiting for market to open...', style='dim')
                time.sleep(60)
                continue
            scan_count += 1
            account = executor.get_account()
            portfolio_value = account.get('portfolio_value', account.get('equity', day_start_value))
            positions = executor.get_positions()
            daily_pnl = portfolio_value - day_start_value
            daily_pnl_pct = daily_pnl / day_start_value if day_start_value > 0 else 0
            rm.update(portfolio_value, daily_pnl)
            if positions:
                pos_table = Table(title='Current Positions', show_header=True, header_style='bold cyan', expand=False)
                pos_table.add_column('Stock', width=8)
                pos_table.add_column('Shares', justify='right', width=8)
                pos_table.add_column('Entry', justify='right', width=10)
                pos_table.add_column('Current', justify='right', width=10)
                pos_table.add_column('PnL', justify='right', width=12)
                for p in positions:
                    pnl = p.get('unrealized_pnl', 0)
                    pnl_color = 'green' if pnl >= 0 else 'red'
                    sign = '+' if pnl >= 0 else ''
                    pos_table.add_row(p.get('symbol', ''), str(p.get('qty', 0)), f"${p.get('avg_entry', 0):.2f}", f"${p.get('current_price', 0):.2f}", Text(f'{sign}${pnl:,.2f}', style=pnl_color))
                console.print(pos_table)
            pnl_color = 'green' if daily_pnl >= 0 else 'red'
            pnl_sign = '+' if daily_pnl >= 0 else ''
            console.print(f'  Portfolio: [bold]${portfolio_value:,.2f}[/bold]  |  Daily PnL: [{pnl_color}]{pnl_sign}${daily_pnl:,.2f}[/]')
            trades_this_scan = _run_scan_cycle(config, fetcher, fe, rm, executor, agent, symbols, seq_length, portfolio_value, positions, daily_pnl, daily_pnl_pct, is_autopilot, scan_count)
            if trades_this_scan == 0:
                console.print('  No trades this scan.', style='dim')
            risk_status = rm.get_status()
            dash.update(portfolio_value=portfolio_value, daily_pnl=daily_pnl, daily_pnl_pct=daily_pnl_pct * 100, win_rate=risk_status.get('win_rate', 0) * 100, total_trades=risk_status.get('total_trades', 0), open_positions=positions, recent_trades=executor.trades_today, risk_status=risk_status)
            tf = config.get('TIMEFRAME', '1Hour')
            sleep_seconds = {'1Min': 60, '5Min': 300, '15Min': 900, '1Hour': 3600, '1Day': 3600}.get(tf, 3600)
            console.print(f'\n  Next scan in {sleep_seconds // 60} min. Press Ctrl+C to stop.', style='dim')
            time.sleep(sleep_seconds)
    except KeyboardInterrupt:
        console.print('\n  Trading stopped.', style='bold yellow')
        try:
            account = executor.get_account()
            final_value = account.get('portfolio_value', portfolio_value)
        except Exception:
            final_value = portfolio_value
        executor.daily_summary(final_value, day_start_value)

def _show_menu():
    console.print()
    console.print(Panel('[bold white]What would you like to do?[/bold white]\n\n  [bold cyan]1[/bold cyan]  Backtest       - See how the AI would have performed on past data\n  [bold cyan]2[/bold cyan]  Paper Trade    - Trade with fake money (safe, no risk)\n  [bold cyan]3[/bold cyan]  Live Trade     - Trade with REAL money (you will be warned)\n  [bold cyan]4[/bold cyan]  Train          - Train the AI on historical data\n  [bold cyan]5[/bold cyan]  Exit\n', title='AI Trading Agent', border_style='bright_blue'))
    try:
        choice = input('  Pick a number (1-5): ').strip()
    except (EOFError, KeyboardInterrupt):
        choice = '5'
    return {'1': 'backtest', '2': 'trade', '3': 'live', '4': 'train', '5': 'exit'}.get(choice, None)

def main():
    parser = argparse.ArgumentParser(description='AI Trading Agent')
    parser.add_argument('--mode', choices=['backtest', 'train', 'trade', 'live', 'menu'], default=None)
    args = parser.parse_args()
    config = CONFIG.copy()
    if args.mode:
        config['MODE'] = args.mode
    global logger
    logger = setup_logging(config.get('LOG_FILE', 'trading_agent.log'))
    mode = config['MODE']
    if mode == 'menu' or mode not in ['backtest', 'train', 'trade', 'live']:
        mode = _show_menu()
        if mode is None:
            console.print('  Invalid choice. Try again.', style='red')
            return
        if mode == 'exit':
            console.print('  Goodbye!\n', style='dim')
            return
        config['MODE'] = mode
    if mode == 'backtest':
        run_backtest(config)
    elif mode == 'train':
        run_train(config)
    elif mode == 'trade':
        config['PAPER_TRADING'] = True
        config['LIVE_TRADING_ENABLED'] = False
        run_trade(config)
    elif mode == 'live':
        run_trade(config, force_live=True)
    console.print('\n  AI Trading Agent finished.\n', style='bold green')
if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        console.print('\n  [bold yellow]Process interrupted by user. Exiting...[/bold yellow]')
        sys.exit(0)