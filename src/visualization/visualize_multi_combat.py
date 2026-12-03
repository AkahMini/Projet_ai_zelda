"""Visualisation animée d'un épisode Zelda Multi-Combat avec MaskablePPO.

À lancer depuis la racine du projet :
    python -m src.visualization.visualize_multi_combat

Le script charge le modèle typé existant, simule un épisode, affiche son animation
Matplotlib et peut exporter le même épisode en GIF.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from src.environment.zelda_env import ZeldaEnv
from src.environment.zelda_multi_combat_env import ZeldaMultiCombatEnv


# ============================================================
# CONFIGURATION À ADAPTER EN FCT DU MODELE
# ============================================================

# mettre le chemin d'un multi combat agent 
MODEL_PATH = Path("models/maskable_ppo_typed_combat_seed_123")

# "win" : chercher une victoire ; "loss" : chercher une défaite ; "any" : prendre le premier épisode simulé.
TARGET_OUTCOME = "loss"

BASE_SEED = 1000
MAX_ATTEMPTS = 300
POLICY_RANDOM_SEED = 700
DETERMINISTIC = False

SAVE_GIF = True
OUTPUT_DIR = Path("outputs/animations")
FPS = 2
FRAME_INTERVAL_MS = 500

DEVICE = "cpu"

ACTION_NAMES = {
    0: "Haut",
    1: "Bas",
    2: "Gauche",
    3: "Droite",
    4: "Attaque",
}

TYPE_STYLE = {
    "classic": {
        "label": "Classique",
        "short": "C",
        "color": "#2e9d61",
        "marker": "o",
    },
    "fast": {
        "label": "Rapide",
        "short": "R",
        "color": "#e69a27",
        "marker": "^",
    },
    "resistant": {
        "label": "Résistant",
        "short": "X",
        "color": "#9b59b6",
        "marker": "s",
    },
}


# ============================================================
# ENVIRONNEMENT : mêmes paramètres que l'entraînement typé
# ============================================================


def make_visualization_env():
    """Reconstruit exactement la configuration du multi-combat typé."""

    navigation_env = ZeldaEnv(grid_size=8, max_steps=100)
    obstacles = set(navigation_env.obstacles)
    navigation_env.close()

    enemy_types = [
        {"name": "classic", "max_hp": 3, "speed": 1, "damage": 1},
        {"name": "fast", "max_hp": 2, "speed": 2, "damage": 1},
        {"name": "resistant", "max_hp": 5, "speed": 1, "damage": 1},
    ]

    return ZeldaMultiCombatEnv(
        grid_size=8,
        obstacles=obstacles,
        max_steps=100,
        player_max_hp=8,
        heal_on_kill=2,
        enemy_types=enemy_types,
    )


# ============================================================
# SIMULATION D'UN ÉPISODE ET ENREGISTREMENT DES FRAMES
# ============================================================


def simulate_episode(model, env, seed):
    """Joue un épisode et conserve l'état complet après chaque tour."""

    observation, info = env.reset(seed=seed)
    frames = []

    def snapshot(turn, action_name="Début du combat", reward=0.0,
                 enemy_moves=0, enemy_attacks=0, kills=0, healed=0,
                 outcome=None):
        return {
            "turn": int(turn),
            "player_pos": tuple(int(v) for v in env.player_pos),
            "player_hp": int(env.player_hp),
            "player_max_hp": int(env.player_max_hp),
            "enemy_positions": [
                tuple(int(v) for v in pos) for pos in env.enemy_positions
            ],
            "enemy_hps": [int(v) for v in env.enemy_hps],
            "enemy_max_hps": [int(v) for v in env.enemy_max_hps],
            "enemy_types": [cfg["name"] for cfg in env.enemy_types],
            "action_name": action_name,
            "reward": float(reward),
            "enemy_moves": int(enemy_moves),
            "enemy_attacks": int(enemy_attacks),
            "kills": int(kills),
            "healed": int(healed),
            "outcome": outcome,
        }

    frames.append(snapshot(0))

    while True:
        action_mask = env.action_masks()
        action, _ = model.predict(
            observation,
            deterministic=DETERMINISTIC,
            action_masks=action_mask,
        )
        action = int(np.asarray(action).item())

        observation, reward, terminated, truncated, info = env.step(action)

        outcome = None
        if terminated or truncated:
            if info.get("success", False):
                outcome = "win"
            elif info.get("player_hp", 0) <= 0:
                outcome = "loss"
            else:
                outcome = "timeout"

        frames.append(
            snapshot(
                turn=env.steps,
                action_name=ACTION_NAMES[action],
                reward=reward,
                enemy_moves=info.get("enemy_moves", 0),
                enemy_attacks=info.get("enemy_attacks", 0),
                kills=info.get("kills", 0),
                healed=info.get("healed", 0),
                outcome=outcome,
            )
        )

        if terminated or truncated:
            break

    final_info = dict(info)
    if final_info.get("success", False):
        final_outcome = "win"
    elif final_info.get("player_hp", 0) <= 0:
        final_outcome = "loss"
    else:
        final_outcome = "timeout"

    return frames, final_outcome, final_info


def find_episode(model, env):
    """Trouve un épisode correspondant à TARGET_OUTCOME."""

    if TARGET_OUTCOME not in {"win", "loss", "any", "timeout"}:
        raise ValueError(
            "TARGET_OUTCOME doit être 'win', 'loss', 'timeout' ou 'any'."
        )

    for attempt in range(MAX_ATTEMPTS):
        seed = BASE_SEED + attempt

        # Rend la séquence de décisions stochastiques reproductible.
        torch.manual_seed(POLICY_RANDOM_SEED + attempt)

        frames, outcome, final_info = simulate_episode(model, env, seed)

        if TARGET_OUTCOME == "any" or outcome == TARGET_OUTCOME:
            print(f"Épisode sélectionné : seed={seed}, résultat={outcome}")
            return frames, outcome, seed, final_info

    raise RuntimeError(
        f"Aucun épisode '{TARGET_OUTCOME}' trouvé en {MAX_ATTEMPTS} essais. "
        "Augmente MAX_ATTEMPTS ou choisis TARGET_OUTCOME='any'."
    )


# ============================================================
# DESSIN D'UNE FRAME
# ============================================================


def draw_health_bar(ax, x, y, width, height, value, maximum, color):
    """Dessine une barre de vie normalisée dans le panneau d'informations."""

    ratio = 0.0 if maximum <= 0 else max(0.0, min(1.0, value / maximum))
    ax.add_patch(
        Rectangle(
            (x, y), width, height,
            facecolor="#dedede", edgecolor="#555555", linewidth=0.7,
        )
    )
    if ratio > 0:
        ax.add_patch(
            Rectangle(
                (x, y), width * ratio, height,
                facecolor=color, edgecolor="none",
            )
        )


def draw_frame(ax_grid, ax_info, frame, frames, frame_index, obstacles):
    """Redessine la grille et le panneau d'informations pour une frame."""

    ax_grid.clear()
    ax_info.clear()

    grid_size = 8
    ax_grid.set_xlim(-0.5, grid_size - 0.5)
    ax_grid.set_ylim(grid_size - 0.5, -0.5)
    ax_grid.set_aspect("equal")
    ax_grid.set_xticks(range(grid_size))
    ax_grid.set_yticks(range(grid_size))
    ax_grid.set_xticklabels(range(grid_size))
    ax_grid.set_yticklabels(range(grid_size))
    ax_grid.grid(True, color="#b9b9b9", linewidth=0.8)
    ax_grid.set_facecolor("#f4f0e6")
    ax_grid.set_title("Arène de combat — grille 8 × 8", fontsize=13, weight="bold")

    # Cases obstacles.
    for x, y in obstacles:
        ax_grid.add_patch(
            Rectangle(
                (x - 0.5, y - 0.5), 1, 1,
                facecolor="#454545", edgecolor="#252525", linewidth=1.0,
                zorder=2,
            )
        )
        ax_grid.text(x, y, "■", ha="center", va="center", color="white", fontsize=10, zorder=3)

    # Trajectoire de Link jusque-là.
    player_path = [f["player_pos"] for f in frames[:frame_index + 1]]
    if len(player_path) > 1:
        ax_grid.plot(
            [p[0] for p in player_path],
            [p[1] for p in player_path],
            color="#2878bd", linewidth=2.0, alpha=0.35, zorder=3,
        )

    # Ennemis vivants uniquement. Les ennemis morts restent dans l'état
    # interne, mais ne sont plus dessinés comme des adversaires actifs.
    for i, (position, hp, maximum, enemy_type) in enumerate(zip(
        frame["enemy_positions"],
        frame["enemy_hps"],
        frame["enemy_max_hps"],
        frame["enemy_types"],
    )):
        if hp <= 0:
            continue

        style = TYPE_STYLE[enemy_type]
        x, y = position

        ax_grid.scatter(
            [x], [y], s=780, marker=style["marker"],
            c=style["color"], edgecolors="#222222", linewidths=1.5,
            zorder=5,
        )
        ax_grid.text(
            x, y, style["short"], ha="center", va="center",
            color="white", fontsize=10, weight="bold", zorder=6,
        )

    # Link.
    px, py = frame["player_pos"]
    ax_grid.scatter(
        [px], [py], s=950, marker="*", c="#2474d2",
        edgecolors="#123b69", linewidths=1.3, zorder=7,
    )
    ax_grid.text(
        px, py + 0.27, "LINK", ha="center", va="top",
        color="#174a82", fontsize=8, weight="bold", zorder=8,
    )

    legend_handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#2474d2",
               markeredgecolor="#123b69", markersize=13, label="Link"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TYPE_STYLE["classic"]["color"],
               markeredgecolor="#222222", markersize=10, label="Classique"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=TYPE_STYLE["fast"]["color"],
               markeredgecolor="#222222", markersize=10, label="Rapide"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=TYPE_STYLE["resistant"]["color"],
               markeredgecolor="#222222", markersize=10, label="Résistant"),
    ]
    ax_grid.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.08),
                   ncol=4, frameon=False, fontsize=8)

    # Panneau de droite.
    ax_info.set_xlim(0, 1)
    ax_info.set_ylim(0, 1)
    ax_info.axis("off")

    ax_info.text(0.03, 0.97, f"TOUR {frame['turn']}", fontsize=17, weight="bold", va="top")
    ax_info.text(0.03, 0.91, f"Action de Link : {frame['action_name']}", fontsize=11, va="top")
    ax_info.text(0.03, 0.86, f"Récompense du tour : {frame['reward']:+.2f}", fontsize=10, color="#444444", va="top")

    # Barre de vie de Link.
    ax_info.text(0.03, 0.78, f"LINK — {frame['player_hp']} / {frame['player_max_hp']} PV", fontsize=11, weight="bold")
    draw_health_bar(
        ax_info, 0.03, 0.72, 0.91, 0.035,
        frame["player_hp"], frame["player_max_hp"], "#2878bd",
    )

    ax_info.text(0.03, 0.64, "ENNEMIS", fontsize=12, weight="bold")
    y_positions = [0.55, 0.40, 0.25]

    for i, y in enumerate(y_positions):
        enemy_type = frame["enemy_types"][i]
        style = TYPE_STYLE[enemy_type]
        hp = frame["enemy_hps"][i]
        maximum = frame["enemy_max_hps"][i]
        x_pos, y_pos = frame["enemy_positions"][i]

        status = "ÉLIMINÉ" if hp <= 0 else f"{hp}/{maximum} PV"
        ax_info.text(
            0.03, y + 0.055,
            f"{i + 1}. {style['label']} — {status}",
            fontsize=10, weight="bold" if hp > 0 else "normal",
            color=style["color"] if hp > 0 else "#888888",
        )
        draw_health_bar(
            ax_info, 0.03, y, 0.91, 0.025,
            hp, maximum, style["color"],
        )
        ax_info.text(
            0.03, y - 0.035,
            f"Position : ({x_pos}, {y_pos})",
            fontsize=8, color="#555555",
        )

    # Événements de ce tour.
    ax_info.text(0.03, 0.17, "ÉVÉNEMENTS DU TOUR", fontsize=10, weight="bold")
    events = []
    if frame["enemy_moves"]:
        events.append(f"Ennemis : {frame['enemy_moves']} case(s) parcourue(s)")
    if frame["enemy_attacks"]:
        events.append(f"Attaques ennemies : {frame['enemy_attacks']}")
    if frame["kills"]:
        events.append(f"Ennemi(s) éliminé(s) : {frame['kills']}")
    if frame["healed"]:
        events.append(f"Régénération : +{frame['healed']} PV")
    if not events:
        events.append("Aucun événement particulier")

    ax_info.text(0.03, 0.135, "\n".join(events), fontsize=9, va="top", linespacing=1.5)

    if frame["outcome"]:
        labels = {
            "win": "VICTOIRE DE LINK",
            "loss": "DÉFAITE DE LINK",
            "timeout": "LIMITE DE TEMPS",
        }
        colors = {"win": "#238b57", "loss": "#c0392b", "timeout": "#b9770e"}
        ax_info.text(
            0.03, 0.015, labels[frame["outcome"]],
            fontsize=13, weight="bold", color=colors[frame["outcome"]],
        )


# ============================================================
# ANIMATION ET EXPORT GIF
# ============================================================


def create_animation(frames, outcome, seed, env):
    fig = plt.figure(figsize=(12, 7.5), constrained_layout=True)
    grid_spec = fig.add_gridspec(1, 2, width_ratios=[1.15, 0.85])
    ax_grid = fig.add_subplot(grid_spec[0, 0])
    ax_info = fig.add_subplot(grid_spec[0, 1])

    fig.suptitle(
        f"Zelda — combat contre trois ennemis | seed {seed} | {outcome.upper()}",
        fontsize=15,
        weight="bold",
    )

    def update(frame_index):
        draw_frame(
            ax_grid,
            ax_info,
            frames[frame_index],
            frames,
            frame_index,
            env.obstacles,
        )
        return []

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=FRAME_INTERVAL_MS,
        repeat=False,
        blit=False,
    )

    if SAVE_GIF:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        gif_path = OUTPUT_DIR / f"multi_combat_{outcome}_seed_{seed}.gif"
        print(f"\nExport du GIF : {gif_path}")
        try:
            animation.save(
                gif_path,
                writer=PillowWriter(fps=FPS),
                dpi=110,
            )
            print("GIF enregistré avec succès.")
        except Exception as exc:
            print(f"Impossible d'enregistrer le GIF : {exc}")
            print("Vérifie que Pillow est installé : python -m pip install pillow")

    plt.show()
    return animation


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================


def main():
    model_file = MODEL_PATH if MODEL_PATH.suffix == ".zip" else Path(str(MODEL_PATH) + ".zip")
    if not MODEL_PATH.exists() and not model_file.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}\n"
            "Vérifie MODEL_PATH en haut du fichier."
        )

    print(f"Chargement du modèle : {MODEL_PATH}")
    model = MaskablePPO.load(str(MODEL_PATH), device=DEVICE)

    env = make_visualization_env()

    # Vérifier que le modèle correspond bien à l'observation à 3 ennemis.
    if model.observation_space.shape != env.observation_space.shape:
        env.close()
        raise ValueError(
            "Le modèle chargé n'est pas compatible avec cet environnement : "
            f"observation du modèle={model.observation_space.shape}, "
            f"observation attendue={env.observation_space.shape}. "
            "Charge le modèle entraîné avec les trois types d'ennemis."
        )

    if getattr(model.action_space, "n", None) != getattr(env.action_space, "n", None):
        env.close()
        raise ValueError(
            "L'espace d'actions du modèle ne correspond pas à celui de l'environnement."
        )

    print(f"Environnement créé. Observation : {env.observation_space.shape}")
    print("Recherche d'un épisode à visualiser...")

    frames, outcome, used_seed, final_info = find_episode(model, env)

    print("\n=== Résumé du combat sélectionné ===")
    print(f"Résultat : {outcome}")
    print(f"Seed de l'environnement : {used_seed}")
    print(f"Nombre de tours : {frames[-1]['turn']}")
    print(f"PV finaux de Link : {final_info['player_hp']}/{env.player_max_hp}")
    print(f"PV finaux des ennemis : {final_info['enemy_hps']}")

    create_animation(frames, outcome, used_seed, env)
    env.close()


if __name__ == "__main__":
    main()