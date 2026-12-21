"""
Training loop shared by every model (T8, decisions D2, D3, D4).

One call of train_one_run() trains one model on one fold with one seed:

  - loss: class-weighted cross-entropy (T6 D2), weights from the fold's
    training labels (T5 D6)
  - optimiser: AdamW (Adam with decoupled weight decay), fixed settings
    from config.py, gradient clipping
  - mini-batches of 64 windows in a seeded random order (T5 D6)
  - early stopping on the *class-weighted* validation cross-entropy, so the
    stopping rule matches the training objective; the weights of the best
    epoch are kept
  - hard stop after config.MAX_TRAINING_SECONDS (15 minutes, from the brief)

The logistic baseline goes through exactly the same loop, so a difference
between models comes from the model, not from how it was trained.
"""

import copy
import logging
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

import config
from src.dataset import iterate_minibatches
from src.models import build_model

log = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """What one training run produced."""
    model_name: str
    fold_number: int
    seed: int
    model: nn.Module                       # with the weights of the best epoch, in eval mode
    feature_indices: list                  # which of the 9 features the model saw
    best_epoch: int                        # counted from 1
    epochs_run: int
    best_val_loss: float                   # class-weighted cross-entropy
    stop_reason: str                       # "early stop", "max epochs" or "time limit"
    seconds: float
    train_losses: list = field(default_factory=list)
    val_losses: list = field(default_factory=list)


def set_torch_determinism():
    """
    Make PyTorch repeat itself exactly (D4).
    One thread: the order of floating-point sums then never changes, so the
    same seed gives bit-identical weights on any machine with this build.
    """
    torch.set_num_threads(config.TORCH_THREADS)
    torch.use_deterministic_algorithms(True)


def weighted_cross_entropy(logits, labels, class_weights):
    """Mean of -w[y] * ln p(y), normalised by the sum of the weights (PyTorch's rule)."""
    return nn.functional.cross_entropy(logits, labels, weight=class_weights)


def all_feature_indices():
    return list(range(len(config.FEATURE_COLUMNS)))


def train_one_run(model_name, dataset, seed, feature_indices=None,
                  max_epochs=config.MAX_EPOCHS):
    """
    Train one model on one fold with one seed and return a TrainingResult.

    feature_indices : columns of the 9 features to keep (None = all 9).
                      Used by the T7 group ablation, which drops a group
                      and trains from scratch.
    """
    if feature_indices is None:
        feature_indices = all_feature_indices()

    # One seed fixes the initial weights, the dropout masks and the batch order.
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    x_train = torch.from_numpy(dataset.x_train[:, :, feature_indices])
    y_train = torch.from_numpy(dataset.y_train)
    x_val = torch.from_numpy(dataset.x_val[:, :, feature_indices])
    y_val = torch.from_numpy(dataset.y_val)
    class_weights = torch.from_numpy(dataset.class_weights)

    model = build_model(model_name, len(feature_indices))
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATES[model_name],
                                  weight_decay=config.WEIGHT_DECAY)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_without_improvement = 0
    train_losses, val_losses = [], []
    stop_reason = "max epochs"
    start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        # --- one pass over the training windows ---
        model.train()
        loss_sum, sample_count = 0.0, 0
        out_of_time = False
        for batch in iterate_minibatches(len(y_train), config.BATCH_SIZE, rng):
            optimiser.zero_grad()
            loss = weighted_cross_entropy(model(x_train[batch]), y_train[batch], class_weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP_NORM)
            optimiser.step()
            loss_sum += loss.item() * len(batch)
            sample_count += len(batch)
            if time.perf_counter() - start > config.MAX_TRAINING_SECONDS:
                out_of_time = True
                break
        train_losses.append(loss_sum / sample_count)

        # --- validation loss, no dropout, no gradients ---
        model.eval()
        with torch.no_grad():
            val_loss = weighted_cross_entropy(model(x_val), y_val, class_weights).item()
        val_losses.append(val_loss)

        if val_loss < best_loss - config.MIN_IMPROVEMENT:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if out_of_time:
            stop_reason = "time limit"
            log.warning("    %s fold %d seed %d hit the %d-second limit at epoch %d",
                        model_name, dataset.fold_number, seed,
                        config.MAX_TRAINING_SECONDS, epoch)
            break
        if epochs_without_improvement >= config.PATIENCE_EPOCHS:
            stop_reason = "early stop"
            break

    model.load_state_dict(best_state)
    model.eval()
    return TrainingResult(
        model_name=model_name, fold_number=dataset.fold_number, seed=seed, model=model,
        feature_indices=list(feature_indices), best_epoch=best_epoch, epochs_run=len(val_losses),
        best_val_loss=best_loss, stop_reason=stop_reason,
        seconds=time.perf_counter() - start,
        train_losses=train_losses, val_losses=val_losses,
    )


def check_determinism(dataset):
    """
    Train the LSTM twice for 2 epochs with the same seed and check that the
    weights are bit-identical. Cheap (about a second) and catches any
    accidental source of randomness before the long runs start.
    """
    first = train_one_run("lstm", dataset, seed=0, max_epochs=2)
    second = train_one_run("lstm", dataset, seed=0, max_epochs=2)
    for name, weights in first.model.state_dict().items():
        if not torch.equal(weights, second.model.state_dict()[name]):
            raise AssertionError("training is not deterministic: %s differs" % name)
    log.info("Determinism check passed: same seed gives identical weights")


def run_rows(result):
    """One row of the training_run table."""
    return {
        "model": result.model_name, "fold": result.fold_number, "seed": result.seed,
        "features": len(result.feature_indices), "best_epoch": result.best_epoch,
        "epochs_run": result.epochs_run, "best_val_loss": result.best_val_loss,
        "stop_reason": result.stop_reason, "seconds": result.seconds,
    }


def curve_rows(result):
    """Rows of the training_curve table: losses after every epoch."""
    rows = []
    for epoch, (train_loss, val_loss) in enumerate(zip(result.train_losses, result.val_losses), start=1):
        rows.append({"model": result.model_name, "fold": result.fold_number, "seed": result.seed,
                     "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
    return rows
