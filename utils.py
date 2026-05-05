import functools
import logging
import time
from datetime import datetime
from datetime import time as dt_time
from typing import Any, Callable
import pytz

def setup_logging(log_file='trading_agent.log', level=logging.INFO):
    logger = logging.getLogger('TradingAgent')
    logger.setLevel(level)
    if logger.handlers:
        return logger
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_fmt = logging.Formatter('%(asctime)s | %(levelname)-8s | %(message)s', datefmt='%H:%M:%S')
    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter('%(asctime)s | %(levelname)-8s | %(name)s.%(funcName)s:%(lineno)d | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(file_fmt)
    logger.addHandler(file_handler)
    return logger

def retry_with_backoff(max_retries=3, base_delay=1.0, max_delay=30.0, exceptions=(Exception,)):

    def decorator(func):

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = logging.getLogger('TradingAgent')
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = min(base_delay * 2 ** attempt, max_delay)
                        logger.warning(f'[Retry] {func.__name__} failed (attempt {attempt + 1}/{max_retries}): {type(e).__name__}: {e}. Retrying in {delay:.1f}s...')
                        time.sleep(delay)
                    else:
                        logger.error(f'[Retry] {func.__name__} failed after {max_retries + 1} attempts: {type(e).__name__}: {e}')
            raise last_exception
        return wrapper
    return decorator
ET = pytz.timezone('America/New_York')
MARKET_OPEN = dt_time(9, 30)
MARKET_CLOSE = dt_time(16, 0)
US_HOLIDAYS_2024_2025 = {datetime(2024, 1, 1), datetime(2024, 1, 15), datetime(2024, 2, 19), datetime(2024, 3, 29), datetime(2024, 5, 27), datetime(2024, 6, 19), datetime(2024, 7, 4), datetime(2024, 9, 2), datetime(2024, 11, 28), datetime(2024, 12, 25), datetime(2025, 1, 1), datetime(2025, 1, 20), datetime(2025, 2, 17), datetime(2025, 4, 18), datetime(2025, 5, 26), datetime(2025, 6, 19), datetime(2025, 7, 4), datetime(2025, 9, 1), datetime(2025, 11, 27), datetime(2025, 12, 25)}

def is_market_open():
    now_et = datetime.now(ET)
    if now_et.weekday() >= 5:
        return False
    if now_et.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None) in US_HOLIDAYS_2024_2025:
        return False
    current_time = now_et.time()
    return MARKET_OPEN <= current_time <= MARKET_CLOSE

def get_next_market_open():
    from datetime import timedelta as td
    now_et = datetime.now(ET)
    candidate = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    if now_et.time() >= MARKET_OPEN:
        candidate += td(days=1)
    while candidate.weekday() >= 5 or candidate.replace(tzinfo=None) in US_HOLIDAYS_2024_2025:
        candidate += td(days=1)
    return candidate

def safe_divide(numerator, denominator, default=0.0):
    if abs(denominator) < 1e-10:
        return default
    return numerator / denominator

def clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))