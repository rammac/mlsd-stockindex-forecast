"""
The three trained models (T8, decisions D1, D5, D6).

All three take a batch of windows of shape (batch, 20 days, features) and
return logits of shape (batch, 3), one score per class (Sell, Hold, Buy).
The action is the argmax of the logits. Softmax is only used inside the
loss: argmax(logits) == argmax(softmax(logits)), so inference skips it.

  LSTMPolicy        the brief's network (main model):
                    Linear(128) -> LSTM(128) -> LSTM(128) -> Linear(128),
                    plus a policy head Linear(128 -> 3)
  TransformerPolicy matched-size ablation: two causal self-attention layers
                    of width 128, about the same number of parameters
  LogisticPolicy    linear baseline: one Linear(9 -> 3) on the last day only

Abbreviations:
  LSTM = Long Short-Term Memory (a recurrent layer with a gated memory cell)
  ReLU = Rectified Linear Unit, max(0, x)
"""

import math

import torch
from torch import nn

import config

CLASS_COUNT = len(config.CLASS_NAMES)


class LSTMPolicy(nn.Module):
    """
    x (batch, 20, features)
      -> Linear(features -> 128) -> ReLU          applied to every day
      -> LSTM(128) -> dropout -> LSTM(128) -> dropout
      -> hidden state of the last day (batch, 128)
      -> Linear(128 -> 128) -> ReLU               the brief's Linear(128)
      -> policy head Linear(128 -> 3)             logits for Sell, Hold, Buy
    """

    def __init__(self, feature_count, hidden_size=config.HIDDEN_SIZE, dropout=config.DROPOUT):
        super().__init__()
        self.input_layer = nn.Linear(feature_count, hidden_size)
        self.lstm_1 = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.lstm_2 = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.policy_head = nn.Linear(hidden_size, CLASS_COUNT)
        self.dropout = nn.Dropout(dropout)

    def sequence_states(self, x, states=None):
        """
        Run the recurrent part over every day of x.
        Returns (second LSTM output for every day, new states).
        `states` lets the caller carry the memory from one call to the next
        (streaming, one day at a time); None means start from zeros.
        """
        if states is None:
            states = (None, None)
        projected = torch.relu(self.input_layer(x))
        first, state_1 = self.lstm_1(projected, states[0])
        first = self.dropout(first)
        second, state_2 = self.lstm_2(first, states[1])
        second = self.dropout(second)
        return second, (state_1, state_2)

    def head(self, hidden):
        """From a 128-wide hidden state to the 3 logits."""
        return self.policy_head(torch.relu(self.dense(hidden)))

    def last_hidden(self, x):
        """The 128-wide vector the head sees: second LSTM output on the last day."""
        sequence, _ = self.sequence_states(x)
        return sequence[:, -1]

    def forward(self, x):
        return self.head(self.last_hidden(x))


def sinusoidal_positions(length, width):
    """
    Fixed position encoding from "Attention Is All You Need": each day gets
    a pattern of sines and cosines at different frequencies. It has no
    trainable parameters, so the parameter count stays matched to the LSTM.
    """
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(torch.arange(0, width, 2, dtype=torch.float32)
                            * (-math.log(10000.0) / width))
    table = torch.zeros(length, width)
    table[:, 0::2] = torch.sin(positions * frequencies)
    table[:, 1::2] = torch.cos(positions * frequencies)
    return table


class TransformerPolicy(nn.Module):
    """
    Matched-size ablation (design doc T8, D6).

    x -> Linear(features -> 128) + position encoding
      -> 2 causal encoder layers (4 attention heads, feed-forward 256,
         layer normalisation before each block)
      -> output on the last day -> Linear(128 -> 128) -> ReLU -> Linear(128 -> 3)

    "Causal" means day i can only attend to days 1..i, like the LSTM.
    Feed-forward width 256 is chosen so the parameter count matches the
    LSTM's (283,139 vs 282,371, +0.3%).
    """

    HEADS = 4
    FEED_FORWARD = 256
    LAYERS = 2

    def __init__(self, feature_count, hidden_size=config.HIDDEN_SIZE, dropout=config.DROPOUT,
                 window_length=config.WINDOW_LENGTH):
        super().__init__()
        self.input_layer = nn.Linear(feature_count, hidden_size)
        self.register_buffer("positions", sinusoidal_positions(window_length, hidden_size))
        layer = nn.TransformerEncoderLayer(hidden_size, self.HEADS, self.FEED_FORWARD, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, self.LAYERS, enable_nested_tensor=False)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.policy_head = nn.Linear(hidden_size, CLASS_COUNT)

    def head(self, hidden):
        return self.policy_head(torch.relu(self.dense(hidden)))

    def last_hidden(self, x):
        length = x.shape[1]
        projected = self.input_layer(x) + self.positions[:length]
        mask = nn.Transformer.generate_square_subsequent_mask(length)
        encoded = self.encoder(projected, mask=mask, is_causal=True)
        return encoded[:, -1]

    def forward(self, x):
        return self.head(self.last_hidden(x))


class LogisticPolicy(nn.Module):
    """
    Multinomial logistic regression on the last day's features (D5, option A).
    Answers "does a recurrent network beat a linear model of today's state?"
    """

    def __init__(self, feature_count):
        super().__init__()
        self.linear = nn.Linear(feature_count, CLASS_COUNT)

    def forward(self, x):
        return self.linear(x[:, -1])


def build_model(name, feature_count):
    """Create a fresh, untrained model by name (see config.MODEL_NAMES)."""
    if name == "lstm":
        return LSTMPolicy(feature_count)
    if name == "transformer":
        return TransformerPolicy(feature_count)
    if name == "logistic":
        return LogisticPolicy(feature_count)
    raise ValueError("unknown model name: %s" % name)


def count_parameters(model):
    """Number of trainable numbers in the model."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
