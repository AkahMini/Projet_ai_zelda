"""Vérifie les arènes aléatoires de ZeldaMultiCombatEnv.

À lancer depuis la racine du projet :
    python -m tests.test_random_layout
"""

import numpy as np
from gymnasium.utils.env_checker import check_env

from src.environment.zelda_multi_combat_env import ZeldaMultiCombatEnv


ENEMY_TYPES = [
    {"name": "classic", "max_hp": 3, "speed": 1, "damage": 1},
    {"name": "fast", "max_hp": 2, "speed": 2, "damage": 1},
    {"name": "resistant", "max_hp": 5, "speed": 1, "damage": 1},
]


def make_env():
    return ZeldaMultiCombatEnv(
        grid_size=8,
        obstacles=None,
        max_steps=100,
        player_max_hp=8,
        heal_on_kill=2,
        enemy_types=ENEMY_TYPES,
        randomize_layout=True,
        n_random_obstacles=8,
        min_player_exits=2,
        min_enemy_distance=4,
        min_enemy_separation=3,
        max_layout_attempts=500,
    )


def test_seed_layouts(env, n_seeds=100):
    """Chaque seed donne une arène connectée et des spawns valides."""

    for seed in range(n_seeds):
        observation, info = env.reset(seed=seed)

        player = tuple(int(v) for v in env.player_pos)
        enemies = [tuple(int(v) for v in pos) for pos in env.enemy_positions]
        free_cell_count = env.grid_size**2 - len(env.obstacles)

        assert observation.shape == (85,), observation.shape
        assert len(env.obstacles) == 8, (seed, len(env.obstacles))
        assert player not in env.obstacles
        assert len(enemies) == 3
        assert len(set(enemies)) == 3, (seed, enemies)
        assert all(cell not in env.obstacles for cell in enemies)

        # Toutes les cases libres restent dans la même composante connexe.
        reachable = env._grid_distances(player, env.obstacles)
        assert len(reachable) == free_cell_count, (seed, len(reachable), free_cell_count)

        # Vérifier l'encodage des obstacles dans l'observation

        obstacle_start = 2 + 2 * env.n_enemies

        for x in range(env.grid_size):
            for y in range(env.grid_size):

                index = (
                    obstacle_start
                    + x * env.grid_size
                    + y
                )

                expected = float((x, y) in env.obstacles)

                assert observation[index] == expected, (
                    f"Erreur d'encodage à la case {(x, y)}"
                )

        print("Encodage de la carte des obstacles : OK")

        # Link démarre avec au moins deux sorties possibles.
        exits = env._grid_neighbors(player, env.obstacles)
        assert len(exits) >= 2, (seed, player, exits)

        # Chaque ennemi commence à au moins 4 cases de Link.
        for enemy in enemies:
            distance = env._grid_distances(player, env.obstacles).get(enemy)
            assert distance is not None and distance >= 4, (seed, player, enemy, distance)

        # Les ennemis ne commencent pas tous groupés.
        for i in range(len(enemies)):
            for j in range(i + 1, len(enemies)):
                distance = env._grid_distances(enemies[i], env.obstacles).get(enemies[j])
                assert distance is not None and distance >= 3, (seed, enemies, distance)

        # Chaque ennemi conserve un chemin vers Link en tenant compte des
        # cases occupées par les deux autres ennemis.
        for i, enemy in enumerate(enemies):
            other_enemies = {enemies[j] for j in range(3) if j != i}
            distances = env._grid_distances(enemy, env.obstacles | other_enemies)
            assert player in distances, (seed, i, player, enemies)

        assert env.action_masks().any()

    print(f"{n_seeds} seeds : toutes les arènes sont valides et connectées.")


def test_seed_reproducibility():
    """Une même seed reproduit les mêmes obstacles et les mêmes spawns."""

    env_a = make_env()
    env_b = make_env()

    env_a.reset(seed=12345)
    env_b.reset(seed=12345)

    state_a = (
        tuple(int(v) for v in env_a.player_pos),
        tuple(sorted(env_a.obstacles)),
        tuple(tuple(int(v) for v in pos) for pos in env_a.enemy_positions),
    )
    state_b = (
        tuple(int(v) for v in env_b.player_pos),
        tuple(sorted(env_b.obstacles)),
        tuple(tuple(int(v) for v in pos) for pos in env_b.enemy_positions),
    )

    assert state_a == state_b, (state_a, state_b)

    env_a.close() if hasattr(env_a, "close") else None
    env_b.close() if hasattr(env_b, "close") else None

    print("Reproductibilité : la seed 12345 reproduit exactement la même arène.")


def main():
    env = make_env()

    print("=== Vérification Gymnasium ===")
    check_env(env)
    print("check_env : OK")

    print("\n=== Vérification de 100 arènes ===")
    test_seed_layouts(env, n_seeds=100)

    print("\n=== Vérification de la reproductibilité ===")
    test_seed_reproducibility()

    env.close() if hasattr(env, "close") else None
    print("\nTous les tests de génération aléatoire sont réussis !")


if __name__ == "__main__":
    main()
