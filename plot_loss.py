"""Plot training loss (and optional reward/entropy) curves for MarioIA.

Usage:
    python plot_loss.py
    python plot_loss.py --input logs/training_metrics.csv --out logs/loss_curve.png --window 10
    python plot_loss.py --input logs/train_out.log --out logs/dqn_loss_curve.png
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < 2:
        return values.copy()
    w = min(window, len(values))
    kernel = np.ones(w, dtype=np.float64) / w
    # Pad edges so output keeps the same length
    pad_left = w - 1
    padded = np.pad(values, (pad_left, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def load_metrics(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(
            f"Metrics file not found: {path}\n"
            "Run training first (e.g. python agents/agente_CNN.py --train --no-record) "
            "or pass --input logs/train_out.log"
        )

    if path.suffix.lower() == ".csv":
        steps, losses, rewards, entropies = [], [], [], []
        with path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, start=1):
                steps.append(float(row.get("episode", idx)))
                losses.append(float(row["loss"]))
                if "reward" in row and row["reward"] != "":
                    rewards.append(float(row["reward"]))
                if "entropy" in row and row["entropy"] != "":
                    entropies.append(float(row["entropy"]))
        data = {
            "step": np.array(steps, dtype=np.float64),
            "loss": np.array(losses, dtype=np.float64),
        }
        if len(rewards) == len(steps):
            data["reward"] = np.array(rewards, dtype=np.float64)
        if len(entropies) == len(steps):
            data["entropy"] = np.array(entropies, dtype=np.float64)
        return data

    # Fallback: parse text logs (e.g. logs/train_out.log or stdout captures)
    steps, losses, rewards = [], [], []
    ep_loss_re = re.compile(
        r"(?:Ep|Episodio|Rollout)\s+(\d+).*?(?:Loss|loss)[=:\s]+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        re.IGNORECASE,
    )
    rew_re = re.compile(
        r"(?:Reward|avg_reward)[=:\s]+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        re.IGNORECASE,
    )
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = ep_loss_re.search(line)
            if m:
                steps.append(float(m.group(1)))
                losses.append(float(m.group(2)))
                rm = rew_re.search(line)
                if rm:
                    rewards.append(float(rm.group(1)))

    if not losses:
        raise ValueError(f"No loss entries found in {path}")

    data = {
        "step": np.array(steps, dtype=np.float64),
        "loss": np.array(losses, dtype=np.float64),
    }
    if len(rewards) == len(steps):
        data["reward"] = np.array(rewards, dtype=np.float64)
    return data


def plot_with_matplotlib(data: dict[str, np.ndarray], out_path: Path, window: int, show: bool):
    import matplotlib.pyplot as plt

    panels = [("loss", "Loss", "#e74c3c")]
    if "reward" in data:
        panels.append(("reward", "Reward", "#2ecc71"))
    if "entropy" in data:
        panels.append(("entropy", "Entropy", "#3498db"))

    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.6 * len(panels)), sharex=True)
    if len(panels) == 1:
        axes = [axes]

    x = data["step"]
    for ax, (key, title, color) in zip(axes, panels):
        y = data[key]
        ax.plot(x, y, color=color, alpha=0.35, linewidth=1.2, label=f"Raw {title}")
        if len(y) >= 2 and window > 1:
            ma = moving_average(y, window)
            ax.plot(x, ma, color=color, linewidth=2.2, label=f"MA({min(window, len(y))})")
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    axes[0].set_title("MarioIA Training Curves")
    axes[-1].set_xlabel("Episode / Rollout")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot (matplotlib) to {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_with_opencv(data: dict[str, np.ndarray], out_path: Path, window: int):
    import cv2

    panels = [("loss", "Loss", (60, 76, 231))]  # BGR
    if "reward" in data:
        panels.append(("reward", "Reward", (113, 204, 46)))
    if "entropy" in data:
        panels.append(("entropy", "Entropy", (219, 152, 52)))

    width = 1000
    panel_h = 300
    height = panel_h * len(panels) + 40
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    margin_l, margin_r, margin_t, margin_b = 85, 30, 40, 35
    x = data["step"]
    x_min, x_max = float(x.min()), float(x.max())
    if x_max == x_min:
        x_max = x_min + 1.0

    for idx, (key, title, color) in enumerate(panels):
        y = data[key]
        ma = moving_average(y, window) if len(y) >= 2 and window > 1 else y

        top = idx * panel_h + margin_t
        bottom = (idx + 1) * panel_h - margin_b
        left = margin_l
        right = width - margin_r

        y_min = float(min(y.min(), ma.min()))
        y_max = float(max(y.max(), ma.max()))
        if y_max == y_min:
            y_min -= 1.0
            y_max += 1.0
        pad = 0.08 * (y_max - y_min)
        y_min -= pad
        y_max += pad

        # Axes & grid
        cv2.rectangle(img, (left, top), (right, bottom), (210, 210, 210), 1)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gy = int(bottom - frac * (bottom - top))
            val = y_min + frac * (y_max - y_min)
            cv2.line(img, (left, gy), (right, gy), (235, 235, 235), 1)
            cv2.putText(
                img, f"{val:.2f}", (8, gy + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA
            )

        def to_pts(arr):
            pts = []
            for xi, yi in zip(x, arr):
                px = int(left + (xi - x_min) / (x_max - x_min) * (right - left))
                py = int(bottom - (yi - y_min) / (y_max - y_min) * (bottom - top))
                pts.append([px, py])
            return np.array(pts, dtype=np.int32).reshape((-1, 1, 2))

        raw_color = tuple(int(c * 0.4 + 255 * 0.6) for c in color)
        if len(x) >= 2:
            cv2.polylines(img, [to_pts(y)], False, raw_color, 1, cv2.LINE_AA)
            cv2.polylines(img, [to_pts(ma)], False, color, 2, cv2.LINE_AA)
        else:
            pt = to_pts(y)[0, 0]
            cv2.circle(img, (int(pt[0]), int(pt[1])), 4, color, -1)

        cv2.putText(
            img,
            f"{title} (MA window={min(window, len(y))})",
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        img,
        f"Episode / Rollout ({int(x_min)} .. {int(x_max)})",
        (width // 2 - 110, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (50, 50, 50),
        1,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    print(f"Saved plot (OpenCV fallback - install matplotlib for richer plots) to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot MarioIA training loss curve")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("logs/training_metrics.csv"),
        help="Path to training_metrics.csv or training .log file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("logs/loss_curve.png"),
        help="Output PNG path",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=10,
        help="Moving average window size",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plot window (requires matplotlib)",
    )
    args = parser.parse_args()

    data = load_metrics(args.input)
    print(f"Loaded {len(data['loss'])} points from {args.input}")

    try:
        plot_with_matplotlib(data, args.out, args.window, args.show)
    except ImportError:
        plot_with_opencv(data, args.out, args.window)


if __name__ == "__main__":
    main()
