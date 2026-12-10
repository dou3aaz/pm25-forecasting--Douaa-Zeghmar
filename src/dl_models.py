import time
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.base import BaseEstimator, RegressorMixin

SEED = 42


def set_torch_seed(seed: int = SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MLPNet(nn.Module):
    def __init__(self, in_features: int, hidden_sizes=(128, 64), dropout=0.2):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_sizes:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class RNNNet(nn.Module):
    def __init__(self, in_features: int, rnn_type="LSTM", hidden_size=64, num_layers=1, dropout=0.2, bidirectional=False):
        super().__init__()
        rnn_cls = nn.LSTM if rnn_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out_dim, 1))

    def forward(self, x):
        # x: (B, L, F)
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class CNN1DNet(nn.Module):
    def __init__(self, in_features: int, channels=64, kernel_size=2, dropout=0.2):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, channels, kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(channels, 1)

    def forward(self, x):
        # x: (B, L, F) -> (B, F, L)
        h = self.conv(x.transpose(1, 2)).squeeze(-1)
        return self.head(h).squeeze(-1)


class CNNLSTMNet(nn.Module):
    def __init__(self, in_features: int, cnn_channels=32, lstm_hidden=64, dropout=0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, cnn_channels, kernel_size=2, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(cnn_channels, lstm_hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(lstm_hidden, 1))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(h)
        return self.head(out[:, -1, :]).squeeze(-1)


class TransformerNet(nn.Module):
    def __init__(self, in_features: int, d_model=64, nhead=4, num_layers=2, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(in_features, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.proj(x)
        h = self.encoder(h)
        return self.head(h[:, -1, :]).squeeze(-1)


class PatchTSTNet(nn.Module):
    """Lightweight PatchTST-style channel-independent patching Transformer over sequence window."""
    def __init__(self, in_features: int, seq_len=4, patch_len=2, d_model=32, nhead=4, dropout=0.2):
        super().__init__()
        self.patch_len = patch_len
        n_patches = max(1, seq_len // patch_len)
        self.patch_proj = nn.Linear(patch_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Linear(in_features * n_patches * d_model, 1)

    def forward(self, x):
        # x: (B, L, F)
        B, L, F = x.shape
        n_patches = max(1, L // self.patch_len)
        x_trim = x[:, -n_patches * self.patch_len:, :]
        # Channel-independent: (B*F, n_patches, patch_len)
        xp = x_trim.permute(0, 2, 1).contiguous().view(B * F, n_patches, self.patch_len)
        hp = self.encoder(self.patch_proj(xp))
        hp = hp.view(B, -1)
        return self.head(hp).squeeze(-1)


def build_pseudo_sequence(X: np.ndarray, cols: list) -> np.ndarray:
    """
    Construct a 4-step temporal sequence [t-3, t-2, t-1, t] from lag features so sequence models
    (LSTM, GRU, BiLSTM, 1D-CNN, Transformer, PatchTST, CNN-LSTM) operate on true temporal steps
    without crossing gaps or requiring dense contiguous blocks.
    """
    col_idx = {c: i for i, c in enumerate(cols)}
    base_vars = ["AOD", "NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"]
    seq_steps = []
    # Steps t-3, t-2, t-1, t
    for step_lag in [3, 2, 1, 0]:
        step_feats = []
        for v in base_vars:
            if step_lag == 0:
                step_feats.append(X[:, col_idx[v]])
            elif f"{v}_lag{step_lag}" in col_idx:
                step_feats.append(X[:, col_idx[f"{v}_lag{step_lag}"]])
            elif f"{v}_lag1" in col_idx:
                step_feats.append(X[:, col_idx[f"{v}_lag1"]])
            else:
                step_feats.append(X[:, col_idx[v]])
        # Past target pm25 channel strictly lagged by +1 relative to step_lag (t-3->lag3, t-2->lag2, t-1->lag1, t->lag1)
        pm_lag = max(1, step_lag)
        pm_col = f"pm25_lag{pm_lag}" if f"pm25_lag{pm_lag}" in col_idx else "pm25_lag1"
        step_feats.append(X[:, col_idx[pm_col]])
        seq_steps.append(np.stack(step_feats, axis=-1))
    # Stack along time axis -> (N, 4, 9)
    return np.stack(seq_steps, axis=1).astype(np.float32)


class TorchTabularRegressor(BaseEstimator, RegressorMixin):
    """Scikit-learn compatible wrapper for PyTorch tabular and sequence models with early stopping."""
    def __init__(
        self,
        arch="MLP",
        hidden_size=64,
        num_layers=1,
        dropout=0.2,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=256,
        max_epochs=25,
        patience=5,
        seed=SEED,
    ):
        self.arch = arch
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed

    def _make_net(self, in_dim: int):
        if self.arch == "MLP":
            return MLPNet(in_dim, hidden_sizes=(self.hidden_size * 2, self.hidden_size), dropout=self.dropout)
        elif self.arch == "LSTM":
            return RNNNet(in_dim, rnn_type="LSTM", hidden_size=self.hidden_size, num_layers=self.num_layers, dropout=self.dropout, bidirectional=False)
        elif self.arch == "GRU":
            return RNNNet(in_dim, rnn_type="GRU", hidden_size=self.hidden_size, num_layers=self.num_layers, dropout=self.dropout, bidirectional=False)
        elif self.arch == "BiLSTM":
            return RNNNet(in_dim, rnn_type="LSTM", hidden_size=self.hidden_size, num_layers=self.num_layers, dropout=self.dropout, bidirectional=True)
        elif self.arch == "CNN1D":
            return CNN1DNet(in_dim, channels=self.hidden_size, kernel_size=2, dropout=self.dropout)
        elif self.arch == "CNN_LSTM":
            return CNNLSTMNet(in_dim, cnn_channels=max(16, self.hidden_size // 2), lstm_hidden=self.hidden_size, dropout=self.dropout)
        elif self.arch == "Transformer":
            d_mod = max(4, (int(self.hidden_size) // 4) * 4)
            return TransformerNet(in_dim, d_model=d_mod, nhead=4, num_layers=max(1, self.num_layers), dropout=self.dropout)
        elif self.arch == "PatchTST":
            d_mod = max(16, ((int(self.hidden_size) // 2) // 4) * 4)
            return PatchTSTNet(in_dim, seq_len=4, patch_len=2, d_model=d_mod, nhead=4, dropout=self.dropout)
        raise ValueError(f"Unknown arch: {self.arch}")

    def _prepare_X(self, X):
        cols = list(X.columns) if hasattr(X, "columns") else [f"f{i}" for i in range(X.shape[1])]
        arr = np.asarray(X, dtype=np.float32)
        if self.arch == "MLP":
            return arr
        return build_pseudo_sequence(arr, cols)

    def fit(self, X, y):
        set_torch_seed(self.seed)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X_proc = self._prepare_X(X)
        y_arr = np.asarray(y, dtype=np.float32)

        in_dim = X_proc.shape[-1]
        self.net_ = self._make_net(in_dim).to(self.device_)
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.MSELoss()

        # Internal 10% tail split for early stopping
        n = len(X_proc)
        n_val = max(1, int(0.1 * n))
        X_tr, y_tr = X_proc[:-n_val], y_arr[:-n_val]
        X_es, y_es = X_proc[-n_val:], y_arr[-n_val:]

        tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=self.batch_size, shuffle=True)
        X_es_t = torch.from_numpy(X_es).to(self.device_)
        y_es_t = torch.from_numpy(y_es).to(self.device_)

        best_loss = float("inf")
        best_state = copy.deepcopy(self.net_.state_dict())
        wait = 0

        for _ in range(self.max_epochs):
            self.net_.train()
            for bx, by in tr_loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                pred = self.net_(bx)
                loss = criterion(pred, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                optimizer.step()

            self.net_.eval()
            with torch.no_grad():
                val_loss = float(criterion(self.net_(X_es_t), y_es_t).item())
            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = copy.deepcopy(self.net_.state_dict())
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        self.net_.load_state_dict(best_state)
        self.net_.eval()
        return self

    def predict(self, X):
        X_proc = self._prepare_X(X)
        self.net_.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(X_proc), 2048):
                bx = torch.from_numpy(X_proc[i:i + 2048]).to(self.device_)
                preds.append(self.net_(bx).cpu().numpy())
        return np.concatenate(preds, axis=0)
