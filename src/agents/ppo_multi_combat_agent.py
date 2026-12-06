
from pathlib import Path
from collections import Counter

import numpy as np
from sb3_contrib import MaskablePPO

from src.environment.zelda_env import ZeldaEnv
from src.environment.zelda_multi_combat_env import ZeldaMultiCombatEnv


# ==========================================
# 1. Création de l'environnement
# ==========================================

def make_multi_combat_env():
    """Crée un combat dans une arène générée aléatoirement."""

    enemy_types = [
        {
            "name": "classic",
            "max_hp": 3,
            "speed": 1,
            "damage": 1,
        },
        {
            "name": "fast",
            "max_hp": 2,
            "speed": 2,
            "damage": 1,
        },
        {
            "name": "resistant",
            "max_hp": 5,
            "speed": 1,
            "damage": 1,
        },
    ]

    env = ZeldaMultiCombatEnv(
        grid_size=8,
        obstacles=None,
        max_steps=100,
        player_max_hp=8,
        heal_on_kill=2,
        enemy_types=enemy_types,

        # Génération aléatoire de l'arène
        randomize_layout=True,
        n_random_obstacles=8,
        min_player_exits=2,
        min_enemy_distance=4,
        min_enemy_separation=3,
        max_layout_attempts=500
    )

    return env



# ==========================================
# 2. Entraînement PPO
# ==========================================

def train_ppo(total_timesteps=300_000, seed=123, ent_coef=0.03):
    """Entraîne MaskablePPO contre deux ennemis."""

    env = make_multi_combat_env()

    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        gamma=0.99,
        ent_coef=ent_coef,
        verbose=1,
        seed=seed,
        device="cpu",
    )

    print("\nDébut de l'entraînement PPO multi-combat...")

    model.learn(total_timesteps=total_timesteps)

    print("Entraînement terminé.")

    Path("models").mkdir(parents=True, exist_ok=True)

    model_path = (
        f"models/maskable_ppo_typed_map_1m_seed_{seed}"
    )

    model.save(model_path)

    print(f"Modèle sauvegardé : {model_path}")

    env.close()

    return model


# ==========================================
# 3. Évaluation PPO
# ==========================================

def evaluate_ppo(
    model,
    n_episodes=100,
    seed=1000,
    deterministic=False
):
    """Évalue l'agent contre deux ennemis."""

    env = make_multi_combat_env()

    print(f"\nMode déterministe : {deterministic}")

    rewards = []
    episode_lengths = []
    successful_lengths = []
    victory_hp = []

    successes = 0
    deaths = 0
    timeouts = 0

    total_enemy_moves = 0
    total_enemy_attacks = 0
    total_kills = 0
    total_healing = 0

    death_details = []
    timeout_details = []

    for episode in range(n_episodes):

        observation, info = env.reset(seed=seed + episode)

        total_reward = 0.0
        steps = 0

        actions_taken = []
        trace = []

        episode_enemy_moves = 0
        episode_enemy_attacks = 0
        episode_kills = 0
        episode_healing = 0

        while True:

            # État avant l'action
            player_before = tuple(
                int(v) for v in env.player_pos
            )

            enemies_before = [
                tuple(int(v) for v in pos)
                for pos in env.enemy_positions
            ]

            player_hp_before = env.player_hp
            enemy_hps_before = env.enemy_hps.copy()

            # Masque des actions autorisées
            action_mask = env.action_masks()

            # Prédiction de PPO
            action, _ = model.predict(
                observation,
                deterministic=deterministic,
                action_masks=action_mask
            )

            action = int(np.asarray(action).item())

            # Exécution de l'action
            observation, reward, terminated, truncated, info = env.step(action)

            # Mise à jour des compteurs
            total_reward += float(reward)
            steps += 1

            actions_taken.append(action)

            episode_enemy_moves += info["enemy_moves"]
            episode_enemy_attacks += info["enemy_attacks"]
            episode_kills += info["kills"]
            episode_healing += info["healed"]

            # État après l'action
            player_after = tuple(
                int(v) for v in env.player_pos
            )

            enemies_after = [
                tuple(int(v) for v in pos)
                for pos in env.enemy_positions
            ]

            # Historique détaillé
            trace.append({
                "player_before": player_before,
                "enemies_before": enemies_before,
                "player_hp_before": player_hp_before,
                "enemy_hps_before": enemy_hps_before,
                "action_mask": action_mask.tolist(),
                "action": action,
                "reward": float(reward),
                "player_after": player_after,
                "enemies_after": enemies_after,
                "player_hp_after": info["player_hp"],
                "enemy_hps_after": info["enemy_hps"],
                "kills": info["kills"],
                "healed": info["healed"],
                "enemy_moves": info["enemy_moves"],
                "enemy_attacks": info["enemy_attacks"]
            })

            if terminated or truncated:
                break

        # ----------------------------------
        # Résultats de l'épisode
        # ----------------------------------

        rewards.append(total_reward)
        episode_lengths.append(steps)

        total_enemy_moves += episode_enemy_moves
        total_enemy_attacks += episode_enemy_attacks
        total_kills += episode_kills
        total_healing += episode_healing

        if info["success"]:

            successes += 1
            successful_lengths.append(steps)
            victory_hp.append(info["player_hp"])

        elif info["player_hp"] <= 0:

            deaths += 1

            death_details.append({
                "episode": episode,
                "player_pos": info["player_pos"],
                "enemy_positions": info["enemy_positions"],
                "player_hp": info["player_hp"],
                "enemy_hps": info["enemy_hps"],
                "steps": steps,
                "actions": dict(Counter(actions_taken)),
                "trace": trace[-15:]
            })

        elif truncated:

            timeouts += 1

            timeout_details.append({
                "episode": episode,
                "player_pos": info["player_pos"],
                "enemy_positions": info["enemy_positions"],
                "player_hp": info["player_hp"],
                "enemy_hps": info["enemy_hps"],
                "steps": steps,
                "trace": trace[-15:]
            })

    # ==========================================
    # 4. Affichage des résultats
    # ==========================================

    print("\n=== Résultats PPO Multi-Combat ===")

    print(f"Épisodes : {n_episodes}")
    print(f"Taux de victoire : {successes / n_episodes:.1%}")
    print(f"Morts de Link : {deaths}")
    print(f"Timeouts : {timeouts}")

    print(f"Récompense moyenne : {np.mean(rewards):.3f}")
    print(f"Actions moyennes : {np.mean(episode_lengths):.2f}")

    if successful_lengths:
        print(
            "Actions moyennes lors des victoires : "
            f"{np.mean(successful_lengths):.2f}"
        )

        print(
            "PV moyens de Link après victoire : "
            f"{np.mean(victory_hp):.2f}"
        )

    print(f"\nEnnemis éliminés : {total_kills}")
    print(f"PV récupérés au total : {total_healing}")

    print(f"Attaques ennemies : {total_enemy_attacks}")
    print(f"Déplacements ennemis : {total_enemy_moves}")

    print(
        "Déplacements moyens par épisode : "
        f"{total_enemy_moves / n_episodes:.2f}"
    )

    print(
        "Attaques ennemies moyennes par épisode : "
        f"{total_enemy_attacks / n_episodes:.2f}"
    )

    # ==========================================
    # 5. Analyse des défaites
    # ==========================================

    print("\n=== Analyse des défaites ===")

    for result in death_details[:5]:

        print(f"\nÉpisode {result['episode']}")
        print(f"Position Link : {result['player_pos']}")
        print(f"Positions ennemies : {result['enemy_positions']}")
        print(f"PV Link : {result['player_hp']}")
        print(f"PV ennemis : {result['enemy_hps']}")
        print(f"Actions : {result['steps']}")

        print("\nDerniers états :")

        for state in result["trace"]:
            print(state)

    # ==========================================
    # 6. Analyse des timeouts
    # ==========================================

    print("\n=== Analyse des timeouts ===")

    for result in timeout_details[:5]:

        print(f"\nÉpisode {result['episode']}")
        print(f"Position Link : {result['player_pos']}")
        print(f"Positions ennemies : {result['enemy_positions']}")
        print(f"PV Link : {result['player_hp']}")
        print(f"PV ennemis : {result['enemy_hps']}")
        print(f"Actions : {result['steps']}")

        for state in result["trace"]:
            print(state)

    env.close()


# ==========================================
# 7. Programme principal
# ==========================================

if __name__ == "__main__":

    """
    model = train_ppo(
        total_timesteps=1_000_000,
        seed=123,
        ent_coef=0.03
    )

    evaluate_ppo(
        model,
        n_episodes=100,
        seed=1000,
        deterministic=False
    )
    """
    
    
    
    model = MaskablePPO.load(
            "models/maskable_ppo_typed_map_1m_seed_123",
            device="cpu"
        )


    for seed in [2000, 3000, 4000, 5000, 6000]:

        print(f"\n===== ÉVALUATION SEED {seed} =====")

        evaluate_ppo(
            model,
            n_episodes=100,
            seed=seed,
            deterministic=False
        )
    