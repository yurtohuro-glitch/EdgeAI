import logging
from typing import Dict, List, Optional, Tuple
import matplotlib
import numpy as np
import pandas as pd
from feature_engineer import FeatureEngineer
matplotlib.use('Agg')
import matplotlib.pyplot as plt
logger = logging.getLogger('TradingAgent')

class Backtester:

    def __init__(self, config):
        self.config = config
        self.initial_capital = config.get('INITIAL_CAPITAL', 100000)
        self.n_splits = config.get('WALK_FORWARD_SPLITS', 5)
        self.commission = config.get('COMMISSION_PCT', 0.0)
        self.feature_engineer = FeatureEngineer(config)

    def generate_signals(self, df):
        if 'composite_signal' not in df.columns:
            df = self.feature_engineer.engineer(df)
        buy_thresh = self.config.get('SIGNAL_BUY_THRESHOLD', 0.3)
        sell_thresh = self.config.get('SIGNAL_SELL_THRESHOLD', -0.3)
        entries = df['composite_signal'] > buy_thresh
        exits = df['composite_signal'] < sell_thresh
        logger.debug(f'Signals: {entries.sum()} entries, {exits.sum()} exits out of {len(df)} bars')
        return (entries, exits)

    def run_backtest(self, df, entries, exits):
        try:
            import vectorbt as vbt
            if hasattr(df.index, 'freq') and df.index.freq:
                freq = df.index.freq
            else:
                freq = pd.infer_freq(df.index) or '1h'
            pf = vbt.Portfolio.from_signals(close=df['close'], entries=entries, exits=exits, init_cash=self.initial_capital, fees=self.commission, freq=freq)
            metrics = self.compute_metrics(pf)
            metrics['portfolio'] = pf
            return metrics
        except ImportError:
            logger.warning('VectorBT not installed — using custom backtest')
            return self._custom_backtest(df, entries, exits)

    def _custom_backtest(self, df, entries, exits):
        cash = self.initial_capital
        shares = 0
        portfolio_values = []
        trades = []
        for i in range(len(df)):
            price = df['close'].iloc[i]
            if entries.iloc[i] and shares == 0:
                shares = int(cash * 0.95 / price)
                cash -= shares * price
                trades.append({'type': 'BUY', 'price': price, 'idx': i})
            elif exits.iloc[i] and shares > 0:
                cash += shares * price
                entry_price = trades[-1]['price'] if trades else price
                trades.append({'type': 'SELL', 'price': price, 'idx': i, 'pnl': (price - entry_price) * shares})
                shares = 0
            portfolio_values.append(cash + shares * price)
        equity = pd.Series(portfolio_values, index=df.index)
        total_return = (equity.iloc[-1] / self.initial_capital - 1) * 100
        returns = equity.pct_change().dropna()
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
        drawdown = equity / equity.cummax() - 1
        max_dd = drawdown.min() * 100
        sell_trades = [t for t in trades if t.get('pnl') is not None]
        wins = [t for t in sell_trades if t['pnl'] > 0]
        losses = [t for t in sell_trades if t['pnl'] <= 0]
        win_rate = len(wins) / len(sell_trades) * 100 if sell_trades else 0
        gross_profit = sum((t['pnl'] for t in wins)) if wins else 0
        gross_loss = abs(sum((t['pnl'] for t in losses))) if losses else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        return {'total_return_pct': total_return, 'sharpe_ratio': sharpe, 'max_drawdown_pct': max_dd, 'win_rate_pct': win_rate, 'profit_factor': profit_factor, 'total_trades': len(sell_trades), 'equity_curve': equity, 'drawdown_curve': drawdown, 'portfolio': None}

    def compute_metrics(self, pf):
        try:
            stats = pf.stats()
            return {'total_return_pct': float(stats.get('Total Return [%]', 0)), 'sharpe_ratio': float(stats.get('Sharpe Ratio', 0)), 'max_drawdown_pct': float(stats.get('Max Drawdown [%]', 0)), 'win_rate_pct': float(stats.get('Win Rate [%]', 0)), 'profit_factor': float(stats.get('Profit Factor', 0)), 'total_trades': int(stats.get('Total Trades', 0)), 'equity_curve': pf.value(), 'drawdown_curve': pf.drawdown()}
        except Exception as e:
            logger.error(f'Metrics extraction error: {e}')
            return {'total_return_pct': 0, 'sharpe_ratio': 0, 'max_drawdown_pct': 0, 'win_rate_pct': 0, 'profit_factor': 0, 'total_trades': 0}

    def walk_forward_validation(self, df, n_splits=None):
        if 'composite_signal' not in df.columns:
            df = self.feature_engineer.engineer(df)
        if n_splits is None:
            n_splits = self.n_splits
        n = len(df)
        fold_size = n // (n_splits + 1)
        results = []
        logger.debug(f'Walk-forward validation: {n_splits} splits, {fold_size} bars/fold')
        for i in range(n_splits):
            train_start = 0
            train_end = fold_size * (i + 1)
            test_start = train_end
            test_end = min(test_start + fold_size, n)
            if test_end <= test_start:
                break
            train_df = df.iloc[train_start:train_end]
            test_df = df.iloc[test_start:test_end]
            logger.debug(f'Fold {i + 1}/{n_splits}: train={len(train_df)}, test={len(test_df)}')
            entries, exits = self.generate_signals(test_df)
            fold_metrics = self.run_backtest(test_df, entries, exits)
            fold_metrics['fold'] = i + 1
            fold_metrics['train_size'] = len(train_df)
            fold_metrics['test_size'] = len(test_df)
            results.append(fold_metrics)
        if results:
            avg_sharpe = np.mean([r['sharpe_ratio'] for r in results])
            avg_return = np.mean([r['total_return_pct'] for r in results])
            worst_dd = min([r['max_drawdown_pct'] for r in results])
            sharpe_str = f'{avg_sharpe:.2f}' if np.isfinite(avg_sharpe) else 'N/A'
            worst_dd_str = f'{worst_dd:.2f}%' if np.isfinite(worst_dd) else 'N/A'
            logger.debug(f"\n{'=' * 50}")
            logger.debug(f'WALK-FORWARD SUMMARY ({n_splits} folds)')
            logger.debug(f'  Avg Sharpe:    {sharpe_str}')
            logger.debug(f'  Avg Return:    {avg_return:.2f}%')
            logger.debug(f'  Worst DD:      {worst_dd_str}')
            logger.debug(f"{'=' * 50}")
        return results

    def plot_results(self, metrics, save_path='backtest_results.png'):
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [3, 1]})
        fig.suptitle('AI Trading Agent — Backtest Results', fontsize=14, fontweight='bold')
        ax1 = axes[0]
        equity = metrics.get('equity_curve')
        if equity is not None:
            ax1.plot(equity.index, equity.values, color='#2196F3', linewidth=1.5, label='Portfolio Value')
            ax1.axhline(y=self.initial_capital, color='gray', linestyle='--', alpha=0.5, label='Initial Capital')
            ax1.fill_between(equity.index, self.initial_capital, equity.values, where=equity.values >= self.initial_capital, alpha=0.1, color='green')
            ax1.fill_between(equity.index, self.initial_capital, equity.values, where=equity.values < self.initial_capital, alpha=0.1, color='red')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        ax2 = axes[1]
        dd = metrics.get('drawdown_curve')
        if dd is not None:
            ax2.fill_between(dd.index, 0, dd.values * 100, color='red', alpha=0.3)
            ax2.plot(dd.index, dd.values * 100, color='red', linewidth=0.8)
        ax2.set_ylabel('Drawdown (%)')
        ax2.set_xlabel('Date')
        ax2.grid(True, alpha=0.3)
        text = f"Return: {metrics.get('total_return_pct', 0):.1f}% | Sharpe: {metrics.get('sharpe_ratio', 0):.2f} | MaxDD: {metrics.get('max_drawdown_pct', 0):.1f}% | WinRate: {metrics.get('win_rate_pct', 0):.1f}% | PF: {metrics.get('profit_factor', 0):.2f}"
        fig.text(0.5, 0.02, text, ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        plt.tight_layout(rect=[0, 0.05, 1, 0.96])
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f'Backtest chart saved to {save_path}')
        plt.close()

    def full_backtest(self, df, symbol='N/A'):
        logger.debug(f'Running full backtest for {symbol} ({len(df)} bars)')
        engineered = self.feature_engineer.engineer(df)
        if engineered.empty:
            logger.error('Feature engineering produced empty DataFrame')
            return {}
        entries, exits = self.generate_signals(engineered)
        metrics = self.run_backtest(engineered, entries, exits)
        self.plot_results(metrics, save_path=f'backtest_{symbol}.png')
        wf_results = self.walk_forward_validation(engineered)
        metrics['walk_forward'] = wf_results
        return metrics
if __name__ == '__main__':
    from utils import setup_logging
    setup_logging()
    np.random.seed(42)
    n = 1000
    dates = pd.date_range('2022-01-01', periods=n, freq='h')
    price = 150 + np.random.randn(n).cumsum() * 0.3
    price = np.maximum(price, 50)
    df = pd.DataFrame({'open': price + np.random.randn(n) * 0.2, 'high': price + abs(np.random.randn(n)) * 0.5, 'low': price - abs(np.random.randn(n)) * 0.5, 'close': price, 'volume': np.random.randint(100000, 1000000, n), 'sentiment': np.random.uniform(-0.2, 0.2, n)}, index=dates)
    bt = Backtester({'INITIAL_CAPITAL': 100000, 'WALK_FORWARD_SPLITS': 3})
    metrics = bt.full_backtest(df, symbol='SYNTHETIC')
    print('✓ Backtest complete')