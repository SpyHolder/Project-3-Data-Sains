"""
Backpropagation Neural Network (BPNN) untuk Klasifikasi Biner.
Implementasi murni menggunakan NumPy (Forward Pass, Binary Cross-Entropy Loss,
Backpropagation via Chain Rule, Optimizer Adam / SGD, Regularisasi L2, Dropout,
Class Weighting, dan Early Stopping).
"""

import numpy as np


class BackpropagationNN:
    def __init__(
        self,
        input_dim: int,
        hidden_layers: list[int],
        learning_rate: float = 0.001,
        epochs: int = 200,
        batch_size: int = 32,
        activation: str = "relu",
        l2_lambda: float = 1e-4,
        dropout_rate: float = 0.0,
        optimizer: str = "adam",
        class_weight: str | dict | None = "balanced",
        early_stopping_patience: int = 25,
        random_state: int = 42,
    ):
        self.input_dim = input_dim
        self.hidden_layers = list(hidden_layers)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.activation = activation
        self.l2_lambda = l2_lambda
        self.dropout_rate = dropout_rate
        self.optimizer = optimizer
        self.class_weight = class_weight
        self.early_stopping_patience = early_stopping_patience
        self.random_state = random_state

        self.layer_dims = [input_dim] + self.hidden_layers + [1]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }
        self.best_epoch: int = 0
        self.threshold: float = 0.5

        self._init_parameters()

    def _init_parameters(self):
        rng = np.random.default_rng(self.random_state)
        self.weights = []
        self.biases = []
        for i in range(len(self.layer_dims) - 1):
            fan_in = self.layer_dims[i]
            fan_out = self.layer_dims[i + 1]
            is_output = i == len(self.layer_dims) - 2
            if not is_output and self.activation == "relu":
                # He initialization
                scale = np.sqrt(2.0 / fan_in)
            else:
                # Xavier / Glorot initialization
                scale = np.sqrt(1.0 / fan_in)
            W = rng.normal(0.0, scale, size=(fan_in, fan_out))
            b = np.zeros((1, fan_out))
            self.weights.append(W)
            self.biases.append(b)

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clipped = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def _activate(self, z: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return np.maximum(0.0, z)
        elif self.activation == "tanh":
            return np.tanh(z)
        elif self.activation == "sigmoid":
            return self._sigmoid(z)
        raise ValueError(f"Unsupported activation: {self.activation}")

    def _activate_deriv(self, z: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return (z > 0.0).astype(float)
        elif self.activation == "tanh":
            t = np.tanh(z)
            return 1.0 - t ** 2
        elif self.activation == "sigmoid":
            s = self._sigmoid(z)
            return s * (1.0 - s)
        raise ValueError(f"Unsupported activation: {self.activation}")

    def _forward(self, X: np.ndarray, training: bool = False, rng=None):
        activations = [X]
        pre_activations = []
        dropout_masks = []
        A = X
        num_layers = len(self.weights)
        for i in range(num_layers):
            Z = A @ self.weights[i] + self.biases[i]
            pre_activations.append(Z)
            if i == num_layers - 1:
                A = self._sigmoid(Z)
                dropout_masks.append(None)
            else:
                A = self._activate(Z)
                if training and self.dropout_rate > 0.0:
                    keep_prob = 1.0 - self.dropout_rate
                    mask = (rng.random(A.shape) < keep_prob).astype(float) / keep_prob
                    A = A * mask
                    dropout_masks.append(mask)
                else:
                    dropout_masks.append(None)
            activations.append(A)
        return activations, pre_activations, dropout_masks

    def _compute_sample_weights(self, y: np.ndarray) -> np.ndarray:
        if self.class_weight is None:
            return np.ones_like(y, dtype=float)
        if self.class_weight == "balanced":
            n = len(y)
            n_pos = max(np.sum(y == 1), 1)
            n_neg = max(np.sum(y == 0), 1)
            w_pos = n / (2.0 * n_pos)
            w_neg = n / (2.0 * n_neg)
            return np.where(y == 1, w_pos, w_neg).astype(float)
        if isinstance(self.class_weight, dict):
            return np.where(y == 1, self.class_weight.get(1, 1.0), self.class_weight.get(0, 1.0)).astype(float)
        return np.ones_like(y, dtype=float)

    def _compute_loss(self, y_true: np.ndarray, y_prob: np.ndarray, sample_weights: np.ndarray) -> float:
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        bce = -(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
        data_loss = float(np.mean(bce * sample_weights))
        l2_loss = 0.5 * self.l2_lambda * sum(float(np.sum(W ** 2)) for W in self.weights) / len(y_true)
        return data_loss + l2_loss

    def _backward(
        self,
        activations: list[np.ndarray],
        pre_activations: list[np.ndarray],
        dropout_masks: list[np.ndarray | None],
        y_true: np.ndarray,
        sample_weights: np.ndarray,
    ):
        m = len(y_true)
        num_layers = len(self.weights)
        dW_list = [None] * num_layers
        db_list = [None] * num_layers

        # Output layer gradient (Sigmoid + Weighted Binary Cross-Entropy)
        A_out = activations[-1]
        dZ = (A_out - y_true) * sample_weights / m

        for i in reversed(range(num_layers)):
            A_prev = activations[i]
            dW = A_prev.T @ dZ + (self.l2_lambda / m) * self.weights[i]
            db = np.sum(dZ, axis=0, keepdims=True)
            dW_list[i] = dW
            db_list[i] = db

            if i > 0:
                dA_prev = dZ @ self.weights[i].T
                if dropout_masks[i - 1] is not None:
                    dA_prev = dA_prev * dropout_masks[i - 1]
                dZ = dA_prev * self._activate_deriv(pre_activations[i - 1])

        return dW_list, db_list

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ):
        X_train = np.asarray(X_train, dtype=float)
        y_train_col = np.asarray(y_train, dtype=float).reshape(-1, 1)
        sw_train = self._compute_sample_weights(y_train_col)

        if X_val is not None and y_val is not None:
            X_val = np.asarray(X_val, dtype=float)
            y_val_col = np.asarray(y_val, dtype=float).reshape(-1, 1)
            sw_val = self._compute_sample_weights(y_val_col)
        else:
            y_val_col = None
            sw_val = None

        rng = np.random.default_rng(self.random_state)
        self._init_parameters()
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

        # Adam state
        m_W = [np.zeros_like(W) for W in self.weights]
        v_W = [np.zeros_like(W) for W in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        step = 0

        best_val_loss = float("inf")
        best_weights = [W.copy() for W in self.weights]
        best_biases = [b.copy() for b in self.biases]
        patience_counter = 0

        n_samples = len(X_train)

        for epoch in range(1, self.epochs + 1):
            indices = rng.permutation(n_samples)
            X_shuf = X_train[indices]
            y_shuf = y_train_col[indices]
            sw_shuf = sw_train[indices]

            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                X_b = X_shuf[start:end]
                y_b = y_shuf[start:end]
                sw_b = sw_shuf[start:end]

                activations, pre_activations, dropout_masks = self._forward(X_b, training=True, rng=rng)
                dW_list, db_list = self._backward(activations, pre_activations, dropout_masks, y_b, sw_b)

                step += 1
                for i in range(len(self.weights)):
                    if self.optimizer == "adam":
                        m_W[i] = beta1 * m_W[i] + (1.0 - beta1) * dW_list[i]
                        v_W[i] = beta2 * v_W[i] + (1.0 - beta2) * (dW_list[i] ** 2)
                        m_W_hat = m_W[i] / (1.0 - beta1 ** step)
                        v_W_hat = v_W[i] / (1.0 - beta2 ** step)
                        self.weights[i] -= self.learning_rate * m_W_hat / (np.sqrt(v_W_hat) + eps_adam)

                        m_b[i] = beta1 * m_b[i] + (1.0 - beta1) * db_list[i]
                        v_b[i] = beta2 * v_b[i] + (1.0 - beta2) * (db_list[i] ** 2)
                        m_b_hat = m_b[i] / (1.0 - beta1 ** step)
                        v_b_hat = v_b[i] / (1.0 - beta2 ** step)
                        self.biases[i] -= self.learning_rate * m_b_hat / (np.sqrt(v_b_hat) + eps_adam)
                    else:
                        self.weights[i] -= self.learning_rate * dW_list[i]
                        self.biases[i] -= self.learning_rate * db_list[i]

            # Evaluate end-of-epoch metrics
            train_prob = self.predict_proba(X_train).reshape(-1, 1)
            train_loss = self._compute_loss(y_train_col, train_prob, sw_train)
            train_acc = float(np.mean((train_prob >= 0.5).astype(int) == y_train_col))
            self.history["train_loss"].append(round(train_loss, 6))
            self.history["train_acc"].append(round(train_acc, 6))

            if X_val is not None and y_val_col is not None:
                val_prob = self.predict_proba(X_val).reshape(-1, 1)
                val_loss = self._compute_loss(y_val_col, val_prob, sw_val)
                val_acc = float(np.mean((val_prob >= 0.5).astype(int) == y_val_col))
                self.history["val_loss"].append(round(val_loss, 6))
                self.history["val_acc"].append(round(val_acc, 6))

                if val_loss < best_val_loss - 1e-5:
                    best_val_loss = val_loss
                    best_weights = [W.copy() for W in self.weights]
                    best_biases = [b.copy() for b in self.biases]
                    self.best_epoch = epoch
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if self.early_stopping_patience and patience_counter >= self.early_stopping_patience:
                        break
            else:
                self.best_epoch = epoch

        if X_val is not None:
            self.weights = best_weights
            self.biases = best_biases

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        activations, _, _ = self._forward(X, training=False)
        return activations[-1].ravel()

    def predict(self, X: np.ndarray, threshold: float | None = None) -> np.ndarray:
        t = self.threshold if threshold is None else threshold
        return (self.predict_proba(X) >= t).astype(int)

    def get_architecture_summary(self) -> dict:
        total_params = sum(W.size + b.size for W, b in zip(self.weights, self.biases))
        return {
            "input_neurons": self.input_dim,
            "hidden_layers": self.hidden_layers,
            "num_hidden_layers": len(self.hidden_layers),
            "output_neurons": 1,
            "hidden_activation": self.activation,
            "output_activation": "sigmoid",
            "learning_rate": self.learning_rate,
            "max_epochs": self.epochs,
            "best_epoch": self.best_epoch,
            "batch_size": self.batch_size,
            "optimizer": self.optimizer,
            "l2_lambda": self.l2_lambda,
            "dropout_rate": self.dropout_rate,
            "class_weight": self.class_weight,
            "threshold": self.threshold,
            "total_parameters": int(total_params),
        }
