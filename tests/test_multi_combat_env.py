
import numpy as np

from gymnasium.utils.env_checker import check_env

from src.environment.zelda_env import ZeldaEnv
from src.environment.zelda_multi_combat_env import ZeldaMultiCombatEnv


# Réutiliser les obstacles de l'environnement de navigation
navigation_env = ZeldaEnv(
    grid_size=8,
    max_steps=100
)

env = ZeldaMultiCombatEnv(
    grid_size=8,
    obstacles=navigation_env.obstacles,
    max_steps=100,
    player_max_hp=6,
    enemy_max_hp=3,
    n_enemies=2,
    heal_on_kill=2
)

navigation_env.close()

# Test de conformité Gymnasium
check_env(env)

# Test de l'observation
observation, info = env.reset(seed=123)

assert observation.shape == (9,)
assert len(env.enemy_positions) == 2
assert len(env.enemy_hps) == 2

print("Observation :", observation)
print("Positions ennemies :", env.enemy_positions)

# ---------------------------------
# Test de la régénération
# ---------------------------------

# Chercher une position libre avec deux voisins accessibles
test_placement_found = False

for x in range(env.grid_size):
    for y in range(env.grid_size):

        player_cell = (x, y)

        if player_cell in env.obstacles:
            continue

        neighbors = []

        for delta in env.action_deltas.values():

            cell = (
                x + int(delta[0]),
                y + int(delta[1])
            )

            nx, ny = cell

            if (
                0 <= nx < env.grid_size
                and 0 <= ny < env.grid_size
                and cell not in env.obstacles
            ):
                neighbors.append(cell)

        if len(neighbors) >= 2:

            env.player_pos = np.array(
                player_cell,
                dtype=np.int32
            )

            env.enemy_positions = [
                np.array(neighbors[0], dtype=np.int32),
                np.array(neighbors[1], dtype=np.int32)
            ]

            test_placement_found = True
            break

    if test_placement_found:
        break

assert test_placement_found

# Link commence avec 4 PV
env.player_hp = 4

# Le premier ennemi a 1 PV, le second en a 3
env.enemy_hps = [1, 3]
env.steps = 0

print("\n=== TEST DE RÉGÉNÉRATION ===")
print("PV Link avant :", env.player_hp)
print("PV ennemis avant :", env.enemy_hps)

# Link attaque et élimine le premier ennemi
observation, reward, terminated, truncated, info = env.step(4)

print("\nPV Link après :", env.player_hp)
print("PV ennemis après :", env.enemy_hps)
print("PV récupérés :", info["healed"])
print("Ennemis éliminés :", info["kills"])
print("Attaques ennemies :", info["enemy_attacks"])

# Vérifications
assert env.enemy_hps[0] == 0
assert env.enemy_hps[1] == 3

# Link passe de 4 à 6 PV grâce au soin,
# puis le deuxième ennemi lui inflige 1 dégât.
assert env.player_hp == 5

assert info["healed"] == 2
assert info["kills"] == 1
assert info["enemy_attacks"] == 1

print("\nTous les tests sont réussis !")

env.close()