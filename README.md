<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Alpaca-API-ffcc00?style=for-the-badge&logo=alpaca&logoColor=black" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

<h1 align="center">⚡ EdgeAI</h1>
<p align="center">
  <strong>An AI-powered stock trading agent that learns, adapts, and trades autonomously.</strong>
</p>
<p align="center">
  Ensemble AI (PPO + LSTM) · Real-time Alpaca execution · Risk-managed · Beautiful terminal UI
</p>

---

## 🧠 What is EdgeAI?

EdgeAI is an autonomous trading agent that combines **reinforcement learning (PPO)** with **LSTM neural networks** to analyze markets and execute trades. It's designed for developers and quant enthusiasts who want a production-ready AI trading system — not a toy.

- **Train** on historical data with one command
- **Backtest** across multiple stocks simultaneously
- **Paper trade** in real-time with Alpaca (zero risk)
- **Live trade** with real money (full risk controls)

> ⚠️ **Disclaimer:** This is an educational and experimental tool. Trading involves substantial risk of loss. Never invest money you cannot afford to lose.

---

## 🎯 Key Features

| Feature | Description |
|---|---|
| 🤖 **Ensemble AI** | PPO reinforcement learning + LSTM time-series prediction working together |
| 📊 **20+ Technical Indicators** | RSI, MACD, Bollinger Bands, EMA crossovers, ATR, Z-scores, and more |
| 🛡️ **Risk Management** | Max drawdown limits, daily loss circuit breakers, ATR-based position sizing |
| 📈 **Backtesting Engine** | Walk-forward validation with Sharpe ratio, win rate, and drawdown analysis |
| 💹 **Live Execution** | Real orders via Alpaca API — paper or live trading |
| 🎮 **Autopilot & Manual** | Let the AI trade autonomously, or approve each trade yourself |
| 🖥️ **Rich Terminal UI** | Beautiful tables, panels, and real-time dashboards powered by Rich |
| 🔧 **Beginner-Friendly** | Interactive menu, plain-English explanations, step-by-step guidance |

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yurtohuro-glitch/EdgeAI.git
cd EdgeAI
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
```

Edit `.env` with your [Alpaca](https://alpaca.markets/) credentials:

```env
ALPACA_API_KEY=your_key_here
ALPACA_SECRET_KEY=your_secret_here
ALPACA_BASE_URL=https://paper-api.alpaca.markets/v2
```

> 💡 Get free API keys at [alpaca.markets](https://alpaca.markets/) — paper trading is completely free.

### 3. Run

```bash
python main.py
```

That's it. The interactive menu will guide you.

---

## 📖 Usage Modes

### Backtest — *"How would the AI have performed?"*
```bash
python main.py --mode backtest
```
Runs the AI strategy against historical data for all configured symbols. Outputs return %, Sharpe ratio, max drawdown, win rate, and a beginner-friendly verdict.

### Train — *"Teach the AI"*
```bash
python main.py --mode train
```
Trains the PPO + LSTM ensemble on historical data. Models are saved to `models/` for later use.

### Paper Trade — *"Trade with fake money"*
```bash
python main.py --mode trade
```
Connects to Alpaca's paper trading API. Real market data, real order execution — zero financial risk.

### Live Trade — *"The real deal"*
```bash
python main.py --mode live
```
Requires double confirmation. All risk controls are active. Start small.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────┐
│                   main.py                       │
│           CLI · Menu · Rich UI                  │
├─────────────┬───────────────┬───────────────────┤
│  Backtest   │    Train      │      Trade        │
├─────────────┴───────────────┴───────────────────┤
│                                                 │
│  ┌──────────┐  ┌──────────────┐  ┌───────────┐  │
│  │  Agent   │  │   Feature    │  │   Risk    │  │
│  │ PPO+LSTM │  │  Engineer    │  │  Manager  │  │
│  └────┬─────┘  └──────┬───────┘  └─────┬─────┘  │
│       │               │               │         │
│  ┌────┴─────┐  ┌──────┴───────┐  ┌─────┴─────┐  │
│  │ Trading  │  │    Data      │  │ Executor  │  │
│  │   Env    │  │   Fetcher    │  │  (Alpaca) │  │
│  └──────────┘  └──────────────┘  └───────────┘  │
│                                                 │
│  ┌──────────┐  ┌──────────────┐                  │
│  │  Config  │  │  Dashboard   │                  │
│  │  (.env)  │  │  (Rich TUI)  │                  │
│  └──────────┘  └──────────────┘                  │
└─────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
alphaforge/
├── main.py              # Entry point — CLI, menus, and display
├── agent.py             # Ensemble AI (PPO reinforcement learning + LSTM)
├── trading_env.py       # Gymnasium environment for RL training
├── executor.py          # Alpaca API order execution
├── risk_manager.py      # Position sizing, drawdown limits, circuit breakers
├── data_fetcher.py      # Historical & real-time market data
├── feature_engineer.py  # 20+ technical indicators
├── backtester.py        # Walk-forward backtesting engine
├── dashboard.py         # Real-time terminal dashboard
├── config.py            # Configuration (loads secrets from .env)
├── utils.py             # Logging & market hour utilities
├── requirements.txt     # Python dependencies
├── .env.example         # API key template (safe to commit)
└── .gitignore           # Excludes secrets, caches, models
```

---

## ⚙️ Configuration

All settings live in `config.py`. Key parameters:

| Parameter | Default | Description |
|---|---|---|
| `SYMBOLS` | AAPL, MSFT, GOOGL, AMZN, TSLA | Stocks to trade |
| `TIMEFRAME` | 1Hour | Candle interval |
| `MAX_DRAWDOWN_PCT` | 10% | Circuit breaker threshold |
| `MAX_RISK_PER_TRADE` | 2% | Max capital per single trade |
| `DAILY_LOSS_LIMIT_PCT` | 3% | Stops trading after daily loss limit |
| `RL_TIMESTEPS` | 100,000 | PPO training steps |
| `ENSEMBLE_RL_WEIGHT` | 0.6 | Weight given to RL vs LSTM signals |
| `INITIAL_CAPITAL` | $100,000 | Starting paper trading balance |

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit PRs.

1. Fork the repo
2. Create your feature branch (`git checkout -b feature/awesome`)
3. Commit your changes (`git commit -m 'Add awesome feature'`)
4. Push to the branch (`git push origin feature/awesome`)
5. Open a Pull Request

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  <strong>If EdgeAI helped you, consider giving it a ⭐</strong>
</p>
