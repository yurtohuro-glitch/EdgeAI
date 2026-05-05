import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import pytz
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from utils import retry_with_backoff
logger = logging.getLogger('TradingAgent')
TIMEFRAME_MAP = {'1Min': TimeFrame.Minute, '5Min': TimeFrame(5, TimeFrameUnit.Minute), '15Min': TimeFrame(15, TimeFrameUnit.Minute), '1Hour': TimeFrame.Hour, '1Day': TimeFrame.Day}

class DataFetcher:

    def __init__(self, config):
        self.config = config
        self.api_key = config.get('ALPACA_API_KEY', '')
        self.secret_key = config.get('ALPACA_SECRET_KEY', '')
        tf_str = config.get('TIMEFRAME', '1Hour')
        self.timeframe = TIMEFRAME_MAP.get(tf_str, TimeFrame.Hour)
        self.tf_str = tf_str
        if self.api_key and self.secret_key:
            self.data_client = StockHistoricalDataClient(api_key=self.api_key, secret_key=self.secret_key)
        else:
            self.data_client = None
        self._sentiment_pipeline = None
        logger.info(f'DataFetcher initialized | TF: {tf_str}')

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def fetch_historical_bars(self, symbol, start=None, end=None):
        et = pytz.timezone('America/New_York')
        if start is None:
            lookback = self.config.get('LOOKBACK_YEARS', 2)
            start = datetime.now(et) - timedelta(days=lookback * 365)
        elif start.tzinfo is None:
            start = et.localize(start)
        if end is None:
            end = datetime.now(et)
        elif end.tzinfo is None:
            end = et.localize(end)
        request = StockBarsRequest(symbol_or_symbols=symbol, timeframe=self.timeframe, start=start, end=end, feed=DataFeed.IEX)
        bars = self.data_client.get_stock_bars(request)
        df = bars.df
        if df.empty:
            logger.warning(f'No bars for {symbol}')
            return pd.DataFrame()
        if isinstance(df.index, pd.MultiIndex):
            df = df.droplevel('symbol')
        df.columns = [c.lower() for c in df.columns]
        expected = ['open', 'high', 'low', 'close', 'volume']
        logger.info(f'Fetched {len(df)} bars for {symbol}')
        return df[expected] if all((c in df.columns for c in expected)) else df

    def fetch_latest_bars(self, symbol, n=100):
        et = pytz.timezone('America/New_York')
        end = datetime.now(et)
        if 'Day' in self.tf_str:
            start = end - timedelta(days=n * 2)
        elif 'Hour' in self.tf_str:
            start = end - timedelta(hours=n * 2)
        else:
            start = end - timedelta(minutes=n * 30)
        df = self.fetch_historical_bars(symbol, start=start, end=end)
        return df.tail(n) if len(df) > n else df

    @retry_with_backoff(max_retries=2, base_delay=1.0)
    def fetch_news(self, symbol, limit=50):
        import requests
        url = 'https://data.alpaca.markets/v1beta1/news'
        headers = {'APCA-API-KEY-ID': self.api_key, 'APCA-API-SECRET-KEY': self.secret_key}
        params = {'symbols': symbol, 'limit': limit, 'sort': 'desc'}
        response = requests.get(url, headers=headers, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        news_items = [{'headline': a.get('headline', ''), 'timestamp': a.get('created_at', ''), 'source': a.get('source', '')} for a in data.get('news', [])]
        logger.info(f'Fetched {len(news_items)} news for {symbol}')
        return news_items

    def _load_sentiment_pipeline(self):
        if self._sentiment_pipeline is None:
            logger.info('Loading FinBERT (ProsusAI/finbert)...')
            from transformers import pipeline as hf_pipeline
            self._sentiment_pipeline = hf_pipeline('sentiment-analysis', model='ProsusAI/finbert', tokenizer='ProsusAI/finbert', device=-1, truncation=True, max_length=512)
            logger.info('FinBERT loaded.')

    def compute_sentiment(self, headlines):
        if not headlines:
            return 0.0
        self._load_sentiment_pipeline()
        label_map = {'positive': 1.0, 'negative': -1.0, 'neutral': 0.0}
        scores = []
        for i in range(0, len(headlines), 16):
            batch = headlines[i:i + 16]
            try:
                results = self._sentiment_pipeline(batch)
                for r in results:
                    scores.append(label_map.get(r['label'].lower(), 0.0) * r['score'])
            except Exception as e:
                logger.warning(f'Sentiment batch error: {e}')
        return float(np.mean(scores)) if scores else 0.0

    def get_market_data(self, symbol, start=None, end=None, include_sentiment=True):
        df = self.fetch_historical_bars(symbol, start=start, end=end)
        if df.empty:
            return df
        if include_sentiment and self.api_key:
            try:
                news = self.fetch_news(symbol, limit=50)
                headlines = [item['headline'] for item in news if item['headline']]
                df['sentiment'] = self.compute_sentiment(headlines) if headlines else 0.0
            except Exception as e:
                logger.warning(f'Sentiment failed for {symbol}: {e}')
                df['sentiment'] = 0.0
        else:
            df['sentiment'] = 0.0
        return df

    def get_multi_symbol_data(self, symbols=None, **kwargs):
        if symbols is None:
            symbols = self.config.get('SYMBOLS', ['AAPL'])
        data = {}
        for sym in symbols:
            try:
                df = self.get_market_data(sym, **kwargs)
                if not df.empty:
                    data[sym] = df
            except Exception as e:
                logger.error(f'Failed {sym}: {e}')
        logger.info(f'Fetched {len(data)}/{len(symbols)} symbols')
        return data
if __name__ == '__main__':
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=500, freq='h', tz='America/New_York')
    price = 150 + np.random.randn(500).cumsum() * 0.5
    df = pd.DataFrame({'open': price + np.random.randn(500) * 0.2, 'high': price + abs(np.random.randn(500)) * 0.5, 'low': price - abs(np.random.randn(500)) * 0.5, 'close': price, 'volume': np.random.randint(100000, 1000000, 500)}, index=dates)
    df['sentiment'] = np.random.uniform(-0.3, 0.3, 500)
    print(f'✓ Synthetic data: {df.shape}, {df.columns.tolist()}')
    print(df.tail())