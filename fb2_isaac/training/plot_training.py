#!/usr/bin/env python3
"""Plot the TensorBoard scalars of one rsl_rl run (small multiples) and write them to a CSV.

Outputs in --out: ``training_summary.png`` (reward, episode length, tracking errors, policy noise ...),
``training_reward_terms.png`` (one panel per reward term) and ``training_scalars.csv``.

Usage (Isaac Lab venv, no GPU):
    python fb2_isaac/training/plot_training.py --run <logs/rsl_rl/.../run folder> --out <dir>
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

SURFACE, INK, MUTED, GRID, SERIES = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
SMOOTH = 25


def smooth(values, n=SMOOTH):
    out, acc = [], []
    for v in values:
        acc.append(v)
        acc = acc[-n:]
        out.append(sum(acc) / len(acc))
    return out


def panels(scalars, tags, title, path, ncols=3):
    tags = [t for t in tags if t in scalars]
    nrows = (len(tags) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 2.7 * nrows), facecolor=SURFACE, squeeze=False)
    for ax, tag in zip(axes.flat, tags):
        steps, values = scalars[tag]
        ax.set_facecolor(SURFACE)
        ax.plot(steps, values, color=SERIES, lw=0.7, alpha=0.28)
        ax.plot(steps, smooth(values), color=SERIES, lw=2)
        ax.set_title(tag, fontsize=9, color=INK, loc="left")
        ax.annotate(f"final {values[-1]:.4g}", (0.98, 0.04), xycoords="axes fraction", ha="right", fontsize=8,
                    color=MUTED)
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    for ax in list(axes.flat)[len(tags):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("PPO iteration", fontsize=8, color=MUTED)
    fig.suptitle(f"{title}  (thin = raw, thick = mean of the last {SMOOTH} iterations)", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    print(f"wrote {path} ({len(tags)} panels)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    acc = EventAccumulator(args.run, size_guidance={"scalars": 0})
    acc.Reload()
    scalars = {}
    for tag in acc.Tags()["scalars"]:
        events = acc.Scalars(tag)
        scalars[tag] = ([e.step for e in events], [e.value for e in events])
    print("\n".join(f"{t}: n={len(v[0])} final={v[1][-1]:.5g}" for t, v in sorted(scalars.items())))

    reward_terms = sorted(t for t in scalars if t.startswith("Episode_Reward/"))
    summary = [
        "Train/mean_reward",
        "Train/mean_episode_length",
        *sorted(t for t in scalars if t.startswith("Metrics/")),
        *sorted(t for t in scalars if t.startswith("Episode_Termination/")),
        *sorted(t for t in scalars if t.startswith(("Policy/", "Loss/", "Perf/total_fps"))),
    ]
    panels(scalars, summary, "Training summary", os.path.join(args.out, "training_summary.png"))
    panels(scalars, reward_terms, "Reward terms (weighted, per episode second)",
           os.path.join(args.out, "training_reward_terms.png"))

    tags = sorted(scalars)
    by_step = {}
    for tag in tags:
        for step, value in zip(*scalars[tag]):
            by_step.setdefault(step, {})[tag] = value
    with open(os.path.join(args.out, "training_scalars.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["iteration", *tags])
        for step in sorted(by_step):
            writer.writerow([step, *(f"{by_step[step][t]:.6g}" if t in by_step[step] else "" for t in tags)])


if __name__ == "__main__":
    main()
