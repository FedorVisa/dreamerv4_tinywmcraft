"""Console progress, durable CSV metrics and headless Matplotlib training curves.

Rebuild any curve with: python -m dreamerv4.training_trace runs/.../traces/.../tokenizer.csv
Compiled chunks expose individual losses at chunk completion, so their CSV elapsed
times are observation times, not measurements of individual GPU step durations.
"""
import argparse
import csv
import json
import os
import time
import warnings
from collections import deque
from datetime import timedelta
from pathlib import Path

import numpy as np


def plot_curve(path):
    """Render step-wise CSV losses and a trailing 100-step mean to a sibling PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    train = [(int(r["step"]), float(r["train_loss"])) for r in rows if r["train_loss"]]
    validation = [(int(r["step"]), float(r["validation_loss"])) for r in rows if r["validation_loss"]]
    fig, axis = plt.subplots(figsize=(10, 5), layout="constrained")
    try:
        if train:
            steps, losses = np.asarray(train).T
            axis.plot(steps, losses, alpha=0.25, linewidth=0.7, label="Train loss / batch")
            window = min(100, len(losses))
            smooth = np.convolve(losses, np.ones(window) / window, mode="valid")
            axis.plot(steps[window - 1:], smooth, linewidth=1.5, label=f"Train / trailing {window}-step mean")
        if validation:
            steps, losses = np.asarray(validation).T
            axis.plot(steps, losses, "o-", markersize=3, label="Validation / fixed held-out batch")
        axis.set(xlabel="Optimizer step", ylabel="Loss", title=path.stem.replace("_", " ").title())
        axis.grid(alpha=0.2)
        if train or validation:
            axis.legend()
        destination = path.with_suffix(".png")
        temporary = path.with_suffix(".tmp.png")
        fig.savefig(temporary, dpi=160)
        os.replace(temporary, destination)
    finally:
        plt.close(fig)
    return destination


class TrainingTrace:
    """Observe completed steps; never owns model, optimizer or training RNG state."""
    def __init__(self, path, total, *, log_every=100, plot_every=500, tracker=None, local_plots=True):
        if total < 1 or log_every < 1 or plot_every < 1:
            raise ValueError("Trace step counts and intervals must be positive.")
        self.path, self.total = Path(path), total
        self.log_every, self.plot_every = log_every, plot_every
        self.completed, self.last_validation = 0, None
        self.recent = deque(maxlen=100)
        self.last_log, self.last_plot = 0, 0
        self.steady_start, self.steady_step = None, 0
        self.tracker, self.local_plots = tracker, local_plots

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("x", newline="", encoding="utf-8")
        self.writer = csv.writer(self.handle)
        self.writer.writerow(["step", "elapsed_s", "train_loss", "validation_loss"])
        self.handle.flush()
        self.started = time.perf_counter()
        print(f"[{self.path.stem}] 0/{self.total} (0.0%); first update includes JAX compilation", flush=True)
        return self

    def record(self, losses):
        """Append one loss or a completed compiled chunk, flush and report periodically."""
        losses = np.atleast_1d(np.asarray(losses))
        if self.completed + len(losses) > self.total:
            raise ValueError("Trace received more steps than its declared total.")
        now = time.perf_counter()
        for value in losses:
            self.completed += 1
            self.recent.append(float(value))
            self.writer.writerow([self.completed, f"{now - self.started:.6f}", float(value), ""])
        if self.steady_start is None:
            self.steady_start, self.steady_step = now, self.completed
        if (self.completed == self.total or self.completed // self.log_every > self.last_log // self.log_every
                or self.last_log == 0):
            duration = now - self.steady_start
            rate = (self.completed - self.steady_step) / duration if duration > 0 else 0
            eta = str(timedelta(seconds=round((self.total - self.completed) / rate))) if rate else "warming up"
            if self.completed == self.total:
                eta = "0:00:00"
            print(f"[{self.path.stem}] {self.completed}/{self.total} ({100 * self.completed / self.total:.1f}%) | "
                  f"loss {self.recent[-1]:.5f} | mean {np.mean(self.recent):.5f} | "
                  f"{rate:.2f} step/s | ETA {eta} | elapsed {now - self.started:.1f}s", flush=True)
            self.handle.flush()
            self.last_log = self.completed
            if self.tracker is not None:
                values = dict(train_loss=self.recent[-1], train_loss_mean100=float(np.mean(self.recent)),
                              progress_percent=100 * self.completed / self.total,
                              elapsed_s=now - self.started, steps_per_second=rate)
                if rate:
                    values["eta_s"] = (self.total - self.completed) / rate
                self.tracker.log(self.path.stem, self.completed, values)
        if self.completed - self.last_plot >= self.plot_every:
            self.render()

    def validation(self, value):
        """Record an independent held-out evaluation at the current completed step."""
        self.last_validation = float(value)
        self.writer.writerow([self.completed, f"{time.perf_counter() - self.started:.6f}", "", float(value)])
        self.handle.flush()
        print(f"[{self.path.stem}] validation step {self.completed}: {value:.5f} (fixed batch)", flush=True)
        if self.tracker is not None:
            self.tracker.log(self.path.stem, self.completed, dict(validation_loss=float(value)))
        self.render()

    def render(self):
        """Refresh PNG after flushing CSV; a plot error does not discard trained weights."""
        self.handle.flush()
        if self.local_plots:
            try:
                plot_curve(self.path)
            except Exception as error:
                warnings.warn(f"Could not render {self.path}: {error}", RuntimeWarning)
        self.last_plot = self.completed

    def __exit__(self, exc_type, exc_value, traceback):
        self.render()
        self.handle.close()
        status = "failed" if exc_type is not None else ("complete" if self.completed == self.total else "incomplete")
        self.path.with_suffix(".json").write_text(json.dumps(dict(
            status=status, completed_steps=self.completed, total_steps=self.total,
            elapsed_s=time.perf_counter() - self.started, last_validation=self.last_validation,
            error=str(exc_value) if exc_value is not None else None), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild a training curve from a saved metrics CSV")
    parser.add_argument("csv", type=Path)
    print(plot_curve(parser.parse_args().csv))
