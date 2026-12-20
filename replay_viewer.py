from __future__ import annotations
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

from src.agent.bdi_core import FearEBDIAgent
from src.agent.beliefs import BeliefPacket
from src.config import EnvConfig, FearParams, RESPONDER_CAPS, SCOUT_CAPS
from src.env.sar_env import SAREnvironment


def record_episode(variant: str = "full_fear", seed: int = 3, kappa: float = 0.0):
    cfg = EnvConfig()
    params = FearParams(alpha=0.0 if variant == "rational" else 0.55, kappa=kappa)
    team_caps = [SCOUT_CAPS] * 3 + [RESPONDER_CAPS] * 3
    env = SAREnvironment(cfg, team_caps, seed=seed)
    agents = [
        FearEBDIAgent(i, caps, env.grid, env.base_cells, cfg, params, variant=variant)
        for i, caps in enumerate(team_caps)
    ]

    frames = []
    last_pkts: dict[int, BeliefPacket] = {}
    while not env.is_done():
        acts, new_pkts = {}, {}
        for i, ag in enumerate(agents):
            obs = env.get_observation(i)
            inbox = [last_pkts[j] for j in env.comm_neighbors(i) if j in last_pkts]
            acts[i], new_pkts[i] = ag.step(obs, inbox)
        env.step(acts)
        last_pkts = new_pkts

        frames.append({
            "tick": env.tick,
            "hazard": env.hazard.copy(),
            "agents": [
                (b.pos, b.caps.role, b.alive, b.carrying_victim is not None, agents[i].fear, agents[i].mode)
                for i, b in env.bodies.items()
            ],
            "victims": [(v.pos, v.status) for v in env.victims.values()],
            "metrics": env.metrics(),
        })
    return env.grid, params, agents, frames


def play_replay(variant: str = "full_fear", seed: int = 3, kappa: float = 0.0):
    grid, params, agents, frames = record_episode(variant, seed, kappa)
    fig, (ax_map, ax_fear) = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle(f"Fear-EBDI SAR Replay | Variant={variant} | Seed={seed} | kappa={kappa}", fontsize=13)

    def draw(frame_idx: int):
        f = frames[frame_idx]
        ax_map.clear()
        ax_fear.clear()

        # Background grid (walls=dark gray, base=soft green, fire=hot colormap)
        rgb = np.ones((grid.shape[0], grid.shape[1], 3)) * 0.96
        rgb[grid == 1] = [0.22, 0.24, 0.28]
        rgb[grid == 2] = [0.78, 0.95, 0.80]
        ax_map.imshow(rgb, origin="upper")
        fire_mask = np.ma.masked_where(f["hazard"] <= 0.0, f["hazard"])
        ax_map.imshow(fire_mask, cmap="inferno_r", vmin=0.0, vmax=1.0, alpha=0.85, origin="upper")

        # Waiting victims (cyan stars)
        for (vr, vc), st in f["victims"]:
            if st == "waiting":
                ax_map.scatter(vc, vr, marker="*", s=160, c="deepskyblue", edgecolors="black", zorder=4)

        # Agents (Scout=triangle, Responder=circle; color reflects mode)
        mode_colors = {"CALM": "royalblue", "VIGILANT": "gold", "SELF_PRESERVE": "crimson", "DEAD": "black"}
        for idx, ((ar, ac), role, alive, carrying, fear_val, mode) in enumerate(f["agents"]):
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

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=120, repeat=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    play_replay(variant="full_fear", seed=3, kappa=0.0)