import logging
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
logger = logging.getLogger('TradingAgent')

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def compute_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({'macd': macd_line, 'macd_signal': signal_line, 'macd_hist': histogram}, index=series.index)

def compute_bollinger_bands(series, period=20, std_dev=2):
    middle = series.rolling(window=period).mean()
    rolling_std = series.rolling(window=period).std()
    upper = middle + rolling_std * std_dev
    lower = middle - rolling_std * std_dev
    width = upper - lower
    return pd.DataFrame({'bb_lower': lower, 'bb_middle': middle, 'bb_upper': upper, 'bb_width': width}, index=series.index)

def compute_ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def compute_atr(high, low, close, period=14):
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.rolling(window=period).mean()

class FeatureEngineer:

    def __init__(self, config):
        self.config = config
        self.rsi_period = config.get('RSI_PERIOD', 14)
        self.macd_fast = config.get('MACD_FAST', 12)
        self.macd_slow = config.get('MACD_SLOW', 26)
        self.macd_signal = config.get('MACD_SIGNAL', 9)
        self.bb_period = config.get('BB_PERIOD', 20)
        self.bb_std = config.get('BB_STD', 2)
        self.ema_periods = config.get('EMA_PERIODS', [9, 21, 50])
        self.atr_period = config.get('ATR_PERIOD', 14)
        self.lag_periods = config.get('LAG_PERIODS', [1, 3, 5, 10])
        self.zscore_window = config.get('ZSCORE_WINDOW', 20)
        self.signal_weights = config.get('SIGNAL_WEIGHTS', {'rsi': 0.2, 'macd': 0.2, 'bollinger': 0.15, 'ema_crossover': 0.15, 'sentiment': 0.3})
        self.buy_threshold = config.get('SIGNAL_BUY_THRESHOLD', 0.3)
        self.sell_threshold = config.get('SIGNAL_SELL_THRESHOLD', -0.3)

    def add_technical_indicators(self, df):
        df = df.copy()
        new_features = {}
        new_features['rsi'] = compute_rsi(df['close'], self.rsi_period)
        macd_df = compute_macd(df['close'], self.macd_fast, self.macd_slow, self.macd_signal)
        new_features['macd'] = macd_df['macd']
        new_features['macd_hist'] = macd_df['macd_hist']
        new_features['macd_signal_line'] = macd_df['macd_signal']
        bb_df = compute_bollinger_bands(df['close'], self.bb_period, self.bb_std)
        new_features['bb_lower'] = bb_df['bb_lower']
        new_features['bb_middle'] = bb_df['bb_middle']
        new_features['bb_upper'] = bb_df['bb_upper']
        new_features['bb_width'] = bb_df['bb_width']
        for period in self.ema_periods:
            new_features[f'ema_{period}'] = compute_ema(df['close'], period)
        new_features['atr'] = compute_atr(df['high'], df['low'], df['close'], self.atr_period)
        vol_mean = df['volume'].rolling(window=self.zscore_window).mean()
        vol_std = df['volume'].rolling(window=self.zscore_window).std()
        new_features['volume_zscore'] = (df['volume'] - vol_mean) / vol_std.replace(0, np.nan)
        df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)
        logger.info('Added technical indicators (pure pandas)')
        return df

    def add_lag_features(self, df):
        df = df.copy()
        new_features = {}
        for lag in self.lag_periods:
            new_features[f'close_lag_{lag}'] = df['close'].shift(lag)
            new_features[f'volume_lag_{lag}'] = df['volume'].shift(lag)
            if 'rsi' in df.columns:
                new_features[f'rsi_lag_{lag}'] = df['rsi'].shift(lag)
            new_features[f'return_lag_{lag}'] = df['close'].pct_change(lag)
        if new_features:
            df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)
        logger.info(f'Added lag features for periods {self.lag_periods}')
        return df

    def add_spread_imbalance(self, df):
        df = df.copy()
        df['spread_proxy'] = (df['high'] - df['low']) / df['close']
        hl_range = df['high'] - df['low']
        df['imbalance_proxy'] = np.where(hl_range > 0, (df['close'] - df['low']) / hl_range, 0.5) - 0.5
        logger.info('Added spread/imbalance proxy features')
        return df

    def rolling_zscore_normalize(self, df, cols=None, window=None):
        df = df.copy()
        if window is None:
            window = self.zscore_window
        if cols is None:
            exclude = {'open', 'high', 'low', 'close', 'volume', 'sentiment'}
            cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
        new_features = {}
        for col in cols:
            rolling_mean = df[col].rolling(window=window, min_periods=1).mean()
            rolling_std = df[col].rolling(window=window, min_periods=1).std().replace(0, np.nan)
            new_features[f'{col}_norm'] = (df[col] - rolling_mean) / rolling_std
        if new_features:
            df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)
        logger.info(f'Z-score normalized {len(cols)} features (window={window})')
        return df

    def compute_composite_signal(self, df):
        df = df.copy()
        w = self.signal_weights
        df['sig_rsi'] = -1 * (df.get('rsi', pd.Series(50, index=df.index)) - 50) / 50
        if 'macd_hist' in df.columns:
            macd_max = df['macd_hist'].abs().rolling(20, min_periods=1).max().replace(0, 1)
            df['sig_macd'] = (df['macd_hist'] / macd_max).clip(-1, 1)
        else:
            df['sig_macd'] = 0.0
        if all((c in df.columns for c in ['bb_upper', 'bb_lower'])):
            bb_range = (df['bb_upper'] - df['bb_lower']).replace(0, np.nan)
            bb_pos = (df['close'] - df['bb_lower']) / bb_range
            df['sig_bb'] = -1 * (bb_pos - 0.5) * 2
        else:
            df['sig_bb'] = 0.0
        if 'ema_9' in df.columns and 'ema_21' in df.columns:
            ema_diff = df['ema_9'] - df['ema_21']
            ema_scale = df['close'].rolling(20, min_periods=1).std().replace(0, 1)
            df['sig_ema'] = (ema_diff / ema_scale).clip(-1, 1)
        else:
            df['sig_ema'] = 0.0
        df['sig_sentiment'] = df.get('sentiment', pd.Series(0.0, index=df.index))
        df['composite_signal'] = (w.get('rsi', 0.2) * df['sig_rsi'] + w.get('macd', 0.2) * df['sig_macd'] + w.get('bollinger', 0.15) * df['sig_bb'] + w.get('ema_crossover', 0.15) * df['sig_ema'] + w.get('sentiment', 0.3) * df['sig_sentiment']).clip(-1, 1)
        logger.info(f"Composite signal: latest={df['composite_signal'].iloc[-1]:.3f}")
        return df

    def engineer(self, df):
        df = self.add_technical_indicators(df)
        df = self.add_lag_features(df)
        df = self.add_spread_imbalance(df)
        df = self.rolling_zscore_normalize(df)
        df = self.compute_composite_signal(df)
        initial_len = len(df)
        df = df.dropna()
        dropped = initial_len - len(df)
        if dropped > 0:
            logger.info(f'Dropped {dropped} warm-up rows ({len(df)} remaining)')
        return df

    def get_feature_columns(self, df):
        exclude = {'open', 'high', 'low', 'close', 'volume', 'sig_rsi', 'sig_macd', 'sig_bb', 'sig_ema', 'sig_sentiment', 'composite_signal'}
        return [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
if __name__ == '__main__':
    from utils import setup_logging
    setup_logging()
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=500, freq='h')
    price = 150 + np.random.randn(500).cumsum() * 0.5
    df = pd.DataFrame({'open': price + np.random.randn(500) * 0.2, 'high': price + abs(np.random.randn(500)) * 0.5, 'low': price - abs(np.random.randn(500)) * 0.5, 'close': price, 'volume': np.random.randint(100000, 1000000, 500), 'sentiment': np.random.uniform(-0.3, 0.3, 500)}, index=dates)
    fe = FeatureEngineer({})
    result = fe.engineer(df)
    print(f'Input:  {df.shape}')
    print(f'Output: {result.shape}')
    print(f'Features ({len(result.columns)}): {result.columns.tolist()}')
    print(f"Signal range: [{result['composite_signal'].min():.3f}, {result['composite_signal'].max():.3f}]")