"""Replay one episode: the map on the left, each agent's fear on the right.

Run with: python replay_viewer.py [--variant V] [--seed N] [--kappa K]
Add --save-frame FILE --tick T to save one frame instead of opening a window.
"""
from __future__ import annotations
import argparse
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

from src.agent.bdi_core import FEARLESS_VARIANTS, VARIANTS
from src.config import BASE, OBSTACLE, FearParams
from src.simulation import build_episode, run_episode


def record_episode(variant: str = "full_fear", seed: int = 3, kappa: float = 0.0):
    """Run one episode and keep what is needed to draw every tick."""
    params = FearParams(alpha=0.0 if variant in FEARLESS_VARIANTS else 0.55, kappa=kappa)
    env, agents = build_episode(seed, params, variant=variant)
    frames = []

    def record(env, agents) -> None:
        frames.append({
            "tick": env.tick,
            "hazard": env.hazard.copy(),
            "agents": [
                (b.pos, b.caps.role, b.alive, b.carrying_victim is not None, agents[i].mode)
                for i, b in env.bodies.items()
            ],
            "victims": [(v.pos, v.status) for v in env.victims.values()],
            "metrics": env.metrics(),
        })

    run_episode(env, agents, on_tick=record)
    return env.grid, params, agents, frames


def play_replay(
    variant: str = "full_fear",
    seed: int = 3,
    kappa: float = 0.0,
    save_frame: str | None = None,
    tick: int | None = None,
) -> None:
    """Animate an episode, or save the frame at `tick` (default: the last one)."""
    grid, params, agents, frames = record_episode(variant, seed, kappa)
    fig, (ax_map, ax_fear) = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle(f"Fear-EBDI SAR Replay | Variant={variant} | Seed={seed} | kappa={kappa}", fontsize=13)

    def draw(frame_idx: int) -> None:
        """Draw both panels for one frame."""
        f = frames[frame_idx]
        ax_map.clear()
        ax_fear.clear()

        # Background grid (walls=dark gray, base=soft green, fire=hot colormap)
        rgb = np.ones((grid.shape[0], grid.shape[1], 3)) * 0.96
        rgb[grid == OBSTACLE] = [0.22, 0.24, 0.28]
        rgb[grid == BASE] = [0.78, 0.95, 0.80]
        ax_map.imshow(rgb, origin="upper")
        fire_mask = np.ma.masked_where(f["hazard"] <= 0.0, f["hazard"])
        ax_map.imshow(fire_mask, cmap="inferno_r", vmin=0.0, vmax=1.0, alpha=0.85, origin="upper")

        # Waiting victims (cyan stars)
        for (vr, vc), st in f["victims"]:
            if st == "waiting":
                ax_map.scatter(vc, vr, marker="*", s=160, c="deepskyblue", edgecolors="black", zorder=4)

        # Agents (Scout=triangle, Responder=circle; color reflects mode)
        mode_colors = {"CALM": "royalblue", "VIGILANT": "gold", "SELF_PRESERVE": "crimson", "DEAD": "black"}
        for idx, ((ar, ac), role, alive, carrying, mode) in enumerate(f["agents"]):
            marker = "^" if role == "scout" else "o"
            color = mode_colors.get(mode, "gray") if alive else "black"
            edge = "lime" if carrying else "white"
            ax_map.scatter(ac, ar, marker=marker, s=110, c=color, edgecolors=edge, linewidths=1.8, zorder=5)
            ax_map.text(ac + 0.3, ar - 0.3, f"{'S' if role=='scout' else 'R'}{idx}", fontsize=7, weight="bold")

        m = f["metrics"]
        ax_map.set_title(
            f"Tick {f['tick']} | Rescued: {m['rescued']}/{m['total_victims']} | Alive: {m['agents_alive']}/{m['total_agents']}"
        )
        ax_map.set_xticks([])
        ax_map.set_yticks([])

        # Live Fear F_i(t) trajectories
        t_axis = np.arange(1, frame_idx + 2)
        for i, ag in enumerate(agents):
            ls = "--" if ag.caps.role == "scout" else "-"
            ax_fear.plot(t_axis, ag.fear_history[: frame_idx + 1], linestyle=ls, label=f"{ag.caps.role[0].upper()}{i}")
        ax_fear.axhline(params.theta_alert, color="gold", linestyle=":", label=r"$\theta_{\mathrm{alert}}$")
        ax_fear.axhline(params.theta_recover, color="orange", linestyle=":", label=r"$\theta_{\mathrm{recover}}$")
        ax_fear.axhline(params.theta_abort, color="crimson", linestyle=":", label=r"$\theta_{\mathrm{abort}}$")
        ax_fear.set_ylim(-0.02, 1.02)
        ax_fear.set_xlim(0, len(frames) + 2)
        ax_fear.set_xlabel("Tick t")
        ax_fear.set_ylabel("Fear Intensity $F_i(t)$")
        ax_fear.set_title("Team Fear Trajectories & Hysteresis Thresholds")
        ax_fear.legend(loc="upper right", fontsize=8, ncol=2)
        ax_fear.grid(alpha=0.25)

    if save_frame is not None:
        last = len(frames)
        draw(min(max(tick or last, 1), last) - 1)
        plt.tight_layout()
        fig.savefig(save_frame, dpi=100)
        print(f"Saved {save_frame}")
        return

    # Keep a reference to the animation, or Python deletes it before it is shown.
    _animation = FuncAnimation(fig, draw, frames=len(frames), interval=120, repeat=False)
    plt.tight_layout()
    plt.show()


def main() -> None:
    """Read the command line and show or save the replay."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=VARIANTS, default="full_fear")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--kappa", type=float, default=0.0)
    parser.add_argument("--save-frame", metavar="FILE")
    parser.add_argument("--tick", type=int, help="tick to save with --save-frame")
    args = parser.parse_args()
    play_replay(args.variant, args.seed, args.kappa, args.save_frame, args.tick)


if __name__ == "__main__":
    main()
