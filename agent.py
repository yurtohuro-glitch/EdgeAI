import logging
import os
from typing import Dict, Optional, Tuple
import numpy as np
logger = logging.getLogger('TradingAgent')

class RLAgent:

    def __init__(self, config):
        self.config = config
        self.model = None
        self.timesteps = config.get('RL_TIMESTEPS', 100000)

    def train(self, env):
        from stable_baselines3 import PPO
        logger.info(f'Training PPO agent for {self.timesteps} timesteps...')
        self.model = PPO('MlpPolicy', env, learning_rate=self.config.get('RL_LEARNING_RATE', 0.0003), batch_size=self.config.get('RL_BATCH_SIZE', 64), n_epochs=self.config.get('RL_N_EPOCHS', 10), gamma=self.config.get('RL_GAMMA', 0.99), gae_lambda=self.config.get('RL_GAE_LAMBDA', 0.95), verbose=1)
        self.model.learn(total_timesteps=self.timesteps)
        logger.info('PPO training complete.')

    def predict(self, observation):
        if self.model is None:
            return (0, 0.0)
        action, _states = self.model.predict(observation, deterministic=True)
        try:
            obs_tensor = self.model.policy.obs_to_tensor(observation.reshape(1, -1))[0]
            dist = self.model.policy.get_distribution(obs_tensor)
            probs = dist.distribution.probs.detach().cpu().numpy().flatten()
            confidence = float(probs[int(action)])
        except Exception:
            confidence = 0.5
        return (int(action), confidence)

    def save(self, path='models/ppo_agent'):
        if self.model:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.model.save(path)
            logger.info(f'PPO model saved to {path}')

    def load(self, path='models/ppo_agent'):
        from stable_baselines3 import PPO
        self.model = PPO.load(path)
        logger.info(f'PPO model loaded from {path}')

class LSTMPredictor:

    def __init__(self, config):
        self.config = config
        self.seq_length = config.get('LSTM_SEQ_LENGTH', 20)
        self.hidden_size = config.get('LSTM_HIDDEN_SIZE', 64)
        self.num_layers = config.get('LSTM_NUM_LAYERS', 2)
        self.dropout = config.get('LSTM_DROPOUT', 0.2)
        self.epochs = config.get('LSTM_EPOCHS', 50)
        self.lr = config.get('LSTM_LEARNING_RATE', 0.001)
        self.batch_size = config.get('LSTM_BATCH_SIZE', 32)
        self.model = None
        self.input_size = None

    def _build_model(self, input_size):
        import torch.nn as nn

        class LSTMNet(nn.Module):

            def __init__(self, input_sz, hidden_sz, n_layers, drop):
                super().__init__()
                self.lstm = nn.LSTM(input_sz, hidden_sz, n_layers, batch_first=True, dropout=drop if n_layers > 1 else 0)
                self.fc = nn.Sequential(nn.Linear(hidden_sz, 32), nn.ReLU(), nn.Dropout(drop), nn.Linear(32, 1), nn.Sigmoid())

            def forward(self, x):
                lstm_out, _ = self.lstm(x)
                last_hidden = lstm_out[:, -1, :]
                return self.fc(last_hidden).squeeze(-1)
        self.input_size = input_size
        self.model = LSTMNet(input_size, self.hidden_size, self.num_layers, self.dropout)
        return self.model

    def prepare_sequences(self, features, prices):
        X, y = ([], [])
        for i in range(self.seq_length, len(features) - 1):
            X.append(features[i - self.seq_length:i])
            y.append(1.0 if prices[i + 1] > prices[i] else 0.0)
        return (np.array(X, dtype=np.float32), np.array(y, dtype=np.float32))

    def train(self, features, prices):
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        X, y = self.prepare_sequences(features, prices)
        if len(X) < 50:
            logger.warning('Not enough data for LSTM training')
            return {'loss': float('inf'), 'accuracy': 0.0}
        split = int(len(X) * 0.8)
        X_train, X_val = (X[:split], X[split:])
        y_train, y_val = (y[:split], y[split:])
        model = self._build_model(X.shape[2])
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        criterion = nn.BCELoss()
        train_ds = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        model.train()
        best_val_loss = float('inf')
        logger.info(f'Training LSTM: {len(X_train)} samples, {self.epochs} epochs...')
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in train_dl:
                optimizer.zero_grad()
                preds = model(batch_X)
                loss = criterion(preds, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
            avg_loss = epoch_loss / len(train_dl)
            if (epoch + 1) % 10 == 0:
                model.eval()
                with torch.no_grad():
                    val_preds = model(torch.FloatTensor(X_val))
                    val_loss = criterion(val_preds, torch.FloatTensor(y_val)).item()
                    val_acc = ((val_preds > 0.5).float() == torch.FloatTensor(y_val)).float().mean().item()
                model.train()
                logger.info(f'  Epoch {epoch + 1}/{self.epochs}: loss={avg_loss:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.3f}')
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
        logger.info('LSTM training complete.')
        return {'loss': best_val_loss, 'accuracy': val_acc}

    def predict(self, sequence):
        if self.model is None:
            return 0.5
        import torch
        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(sequence).unsqueeze(0)
            prob = self.model(x).item()
        return prob

    def save(self, path='models/lstm_model.pt'):
        if self.model:
            import torch
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(self.model.state_dict(), path)
            logger.info(f'LSTM model saved to {path}')

    def load(self, path='models/lstm_model.pt', input_size=20):
        import torch
        self._build_model(input_size)
        self.model.load_state_dict(torch.load(path, map_location='cpu'))
        self.model.eval()
        logger.info(f'LSTM model loaded from {path}')

class EnsembleAgent:

    def __init__(self, config):
        self.config = config
        self.rl_agent = RLAgent(config)
        self.lstm_predictor = LSTMPredictor(config)
        self.rl_weight = config.get('ENSEMBLE_RL_WEIGHT', 0.6)
        self.lstm_weight = config.get('ENSEMBLE_LSTM_WEIGHT', 0.4)
        self.buy_threshold = config.get('SIGNAL_BUY_THRESHOLD', 0.3)
        self.sell_threshold = config.get('SIGNAL_SELL_THRESHOLD', -0.3)

    def train(self, env, features, prices):
        logger.info('=' * 50)
        logger.info('Training Ensemble Agent')
        logger.info('=' * 50)
        self.rl_agent.train(env)
        self.lstm_predictor.train(features, prices)

    def get_action(self, observation, sequence=None):
        rl_action, rl_conf = self.rl_agent.predict(observation)
        rl_score_map = {0: 0.0, 1: 1.0, 2: -1.0}
        rl_score = rl_score_map.get(rl_action, 0.0) * rl_conf
        if sequence is not None:
            lstm_prob = self.lstm_predictor.predict(sequence)
            lstm_score = (lstm_prob - 0.5) * 2
        else:
            lstm_prob = 0.5
            lstm_score = 0.0
        final_signal = self.rl_weight * rl_score + self.lstm_weight * lstm_score
        if final_signal > self.buy_threshold:
            action = 1
        elif final_signal < self.sell_threshold:
            action = 2
        else:
            action = 0
        confidence = min(abs(final_signal), 1.0)
        reason = f"RL: {['HOLD', 'BUY', 'SELL'][rl_action]}({rl_conf:.2f}) + LSTM: {lstm_prob:.2f} → signal={final_signal:.3f}"
        return (action, confidence, reason)

    def save(self, model_dir='models'):
        os.makedirs(model_dir, exist_ok=True)
        self.rl_agent.save(os.path.join(model_dir, 'ppo_agent'))
        self.lstm_predictor.save(os.path.join(model_dir, 'lstm_model.pt'))

    def load(self, model_dir='models', input_size=20):
        self.rl_agent.load(os.path.join(model_dir, 'ppo_agent'))
        self.lstm_predictor.load(os.path.join(model_dir, 'lstm_model.pt'), input_size)
if __name__ == '__main__':
    from utils import setup_logging
    setup_logging()
    np.random.seed(42)
    n = 500
    n_feat = 20
    data = np.random.randn(n, n_feat).astype(np.float32)
    prices = (150 + np.random.randn(n).cumsum() * 0.3).astype(np.float32)
    prices = np.maximum(prices, 10.0)
    config = {'INITIAL_CAPITAL': 100000, 'MAX_DRAWDOWN_PCT': 0.1, 'MAX_RISK_PER_TRADE': 0.02, 'MAX_OPEN_POSITIONS': 5, 'DAILY_LOSS_LIMIT_PCT': 0.03, 'RL_TIMESTEPS': 5000, 'LSTM_EPOCHS': 5, 'LSTM_SEQ_LENGTH': 20}
    lstm = LSTMPredictor(config)
    metrics = lstm.train(data, prices)
    print(f'✓ LSTM trained: {metrics}')
    seq = data[-20:]
    prob = lstm.predict(seq)
    print(f'✓ LSTM prediction: {prob:.3f}')
    ensemble = EnsembleAgent(config)
    ensemble.lstm_predictor = lstm
    obs = data[-1]
    action, conf, reason = ensemble.get_action(obs, seq)
    print(f"✓ Ensemble: action={['HOLD', 'BUY', 'SELL'][action]}, conf={conf:.3f}, {reason}")