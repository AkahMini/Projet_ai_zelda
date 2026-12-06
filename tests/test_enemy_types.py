
import numpy as np

from gymnasium.utils.env_checker import check_env

from src.environment.zelda_multi_combat_env import ZeldaMultiCombatEnv


ENEMY_TYPES = [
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
    obstacles=set(),
    max_steps=100,
    player_max_hp=8,
    heal_on_kill=2,
    enemy_types=ENEMY_TYPES
)

# =================================
# 1. Vérification Gymnasium
# =================================

check_env(env)

observation, info = env.reset(seed=123)

assert observation.shape == (85,)
assert env.observation_space.shape == (85,)
assert len(env.enemy_positions) == 3
assert len(env.enemy_hps) == 3

print("Observation :", observation)
print("Types :", info["enemy_types"])

# =================================
# 2. Test des vitesses
# =================================

env.player_pos = np.array([0, 0], dtype=np.int32)

env.enemy_positions = [
    np.array([0, 4], dtype=np.int32),
    np.array([4, 0], dtype=np.int32),
    np.array([4, 4], dtype=np.int32),
]

env.enemy_hps = [3, 2, 5]

classic_moves = env._move_enemy_towards_player(0)
fast_moves = env._move_enemy_towards_player(1)
resistant_moves = env._move_enemy_towards_player(2)

print("\n=== TEST DES VITESSES ===")

print("Déplacement classique :", classic_moves)
print("Déplacement rapide :", fast_moves)
print("Déplacement résistant :", resistant_moves)

assert classic_moves == 1
assert fast_moves == 2
assert resistant_moves == 1

# =================================
# 3. Test de régénération
# =================================

env.player_pos = np.array([3, 3], dtype=np.int32)

env.enemy_positions = [
    np.array([3, 4], dtype=np.int32),
    np.array([2, 3], dtype=np.int32),
    np.array([5, 5], dtype=np.int32),
]

env.enemy_hps = [1, 2, 5]
env.player_hp = 4
env.steps = 0

print("\n=== TEST DE RÉGÉNÉRATION ===")

print("PV Link avant :", env.player_hp)
print("PV ennemis avant :", env.enemy_hps)

observation, reward, terminated, truncated, info = env.step(4)

print("PV Link après :", env.player_hp)
print("PV ennemis après :", env.enemy_hps)
print("PV récupérés :", info["healed"])
print("Ennemis éliminés :", info["kills"])
print("Attaques ennemies :", info["enemy_attacks"])

assert info["kills"] == 1
assert info["healed"] == 2
assert info["enemy_attacks"] == 1
assert env.player_hp == 5
assert env.enemy_hps == [0, 2, 5]

print("\nTous les tests sont réussis !")

env.close()