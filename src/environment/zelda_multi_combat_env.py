import gymnasium as gym
from gymnasium import spaces
import numpy as np
from collections import deque


"""
Link :

PV au début du combat               6
Régénération par ennemi éliminé     +2PV
PV maximum                          6

3 ennemis :
Type	    PV	Vitesse	Dégâts	Particularité
Classique	3	1	    1	    Comportement standard
Rapide	    2	2	    1	    Peut parcourir deux cases par tour
Résistant	5	1	    1	    Nécessite davantage d'attaques
"""


class ZeldaMultiCombatEnv(gym.Env):
    """Combat contre plusieurs types d'ennemis mobiles et agressifs.

    En mode randomize_layout=True, chaque reset génère une arène déterministe
    à partir de la seed : obstacles aléatoires, départ de Link aléatoire et
    positions ennemies accessibles, avec une distance minimale de départ.
    """

    TYPE_ENCODING = {
        "classic": [1.0, 0.0, 0.0],
        "fast": [0.0, 1.0, 0.0],
        "resistant": [0.0, 0.0, 1.0],
    }

    def __init__(
        self,
        grid_size=8,
        obstacles=None,
        max_steps=100,
        player_max_hp=8,
        enemy_max_hp=3,
        n_enemies=3,
        heal_on_kill=2,
        enemy_types=None,
        randomize_layout=False,
        n_random_obstacles=8,
        min_player_exits=2,
        min_enemy_distance=4,
        min_enemy_separation=3,
        max_layout_attempts=500,
    ):
        super().__init__()

        self.grid_size = int(grid_size)
        self.base_obstacles = {
            (int(cell[0]), int(cell[1])) for cell in (obstacles or set())
        }
        self.obstacles = set(self.base_obstacles)

        self.max_steps = int(max_steps)
        self.player_max_hp = int(player_max_hp)
        self.enemy_max_hp = int(enemy_max_hp)
        self.heal_on_kill = int(heal_on_kill)

        self.randomize_layout = bool(randomize_layout)
        self.n_random_obstacles = int(n_random_obstacles)
        self.min_player_exits = int(min_player_exits)
        self.min_enemy_distance = int(min_enemy_distance)
        self.min_enemy_separation = int(min_enemy_separation)
        self.max_layout_attempts = int(max_layout_attempts)

        #pas obligatoire mais évite les problèmes
        if self.grid_size < 2:
            raise ValueError("grid_size doit être supérieur ou égal à 2.")
        if self.player_max_hp <= 0 or self.enemy_max_hp <= 0:
            raise ValueError("Les PV maximum doivent être positifs.")
        if self.max_steps <= 0 or self.heal_on_kill < 0:
            raise ValueError("max_steps doit être positif et heal_on_kill non négatif.")
        if self.n_random_obstacles < 0:
            raise ValueError("n_random_obstacles ne peut pas être négatif.")
        if self.min_player_exits < 1:
            raise ValueError("min_player_exits doit être au moins égal à 1.")
        if self.min_enemy_distance < 1 or self.min_enemy_separation < 1:
            raise ValueError("Les distances minimales doivent être positives.")
        if self.max_layout_attempts <= 0:
            raise ValueError("max_layout_attempts doit être positif.")

        # Types d'ennemis par défaut : n_enemies ennemis classiques.
        if enemy_types is None:
            enemy_types = [
                {
                    "name": "classic",
                    "max_hp": self.enemy_max_hp,
                    "speed": 1,
                    "damage": 1,
                }
                for _ in range(n_enemies)
            ]

        self.enemy_types = []
        for enemy_type in enemy_types:
            config = dict(enemy_type)
            name = config.get("name")

            if name not in self.TYPE_ENCODING:
                raise ValueError(f"Type d'ennemi inconnu : {name}")

            config["max_hp"] = int(config["max_hp"])
            config["speed"] = int(config["speed"])
            config["damage"] = int(config["damage"])

            if config["max_hp"] <= 0 or config["speed"] <= 0 or config["damage"] <= 0:
                raise ValueError("Les PV, la vitesse et les dégâts doivent être positifs.")

            self.enemy_types.append(config)

        self.n_enemies = len(self.enemy_types)
        if self.n_enemies == 0:
            raise ValueError("Il faut au moins un ennemi.")

        self.enemy_max_hps = [config["max_hp"] for config in self.enemy_types]

        # Actions : 0 haut, 1 bas, 2 gauche, 3 droite, 4 attaque.
        self.action_deltas = {
            0: np.array([0, -1], dtype=np.int32),
            1: np.array([0, 1], dtype=np.int32),
            2: np.array([-1, 0], dtype=np.int32),
            3: np.array([1, 0], dtype=np.int32),
        }
        self.action_space = spaces.Discrete(5)

        # Observation : Link (2), positions ennemies (2*n), PV Link (1),
        # PV ennemis (n), types one-hot (3*n) => 3 + 6*n valeurs.
        # On rajoute aussi 
        observation_size = (
            3
            + 6 * self.n_enemies
            + self.grid_size * self.grid_size
        )
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(observation_size,),
            dtype=np.float32,
        )

        self.player_pos = np.array([0, 0], dtype=np.int32)
        self.enemy_positions = []
        self.enemy_hps = []
        self.player_hp = self.player_max_hp
        self.steps = 0

    # ------------------------------------------------------------------
    # Outils de grille : voisins et distances BFS
    # ------------------------------------------------------------------

    def _grid_neighbors(self, cell, blocked):
        """Retourne les voisins accessibles d'une case."""
        x, y = cell
        neighbors = []

        for delta in self.action_deltas.values():
            next_cell = (x + int(delta[0]), y + int(delta[1]))
            nx, ny = next_cell

            if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                continue
            if next_cell in blocked:
                continue

            neighbors.append(next_cell)

        return neighbors

    def _grid_distances(self, start, blocked):
        """Calcule les distances BFS depuis start dans une grille donnée."""
        start = tuple(int(v) for v in start)
        blocked = set(blocked)
        blocked.discard(start)

        distances = {start: 0}
        queue = deque([start])

        while queue:
            current = queue.popleft()

            for next_cell in self._grid_neighbors(current, blocked):
                if next_cell in distances:
                    continue

                distances[next_cell] = distances[current] + 1
                queue.append(next_cell)

        return distances

    # ------------------------------------------------------------------
    # Génération d'une arène aléatoire mais structurellement valide
    # ------------------------------------------------------------------

    def _generate_random_layout(self):
        """Génère obstacles et positions avec contraintes de connectivité.

        Les cases libres restent dans une seule composante connexe.
        Link a plusieurs sorties. Chaque ennemi est placé à distance de Link
        et à distance des autres ennemis.
        """
        all_cells = [
            (x, y)
            for x in range(self.grid_size)
            for y in range(self.grid_size)
        ]

        if len(self.base_obstacles) >= len(all_cells):
            raise ValueError("Tous les emplacements de la grille sont bloqués.")

        obstacle_candidates = [
            cell for cell in all_cells if cell not in self.base_obstacles
        ]

        if self.n_random_obstacles > len(obstacle_candidates):
            raise ValueError("Trop d'obstacles demandés pour cette grille.")

        for _attempt in range(self.max_layout_attempts):
            if self.n_random_obstacles:
                selected_indices = self.np_random.choice(
                    len(obstacle_candidates),
                    size=self.n_random_obstacles,
                    replace=False,
                )
                random_obstacles = {
                    obstacle_candidates[int(i)] for i in selected_indices
                }
            else:
                random_obstacles = set()

            candidate_obstacles = self.base_obstacles | random_obstacles
            free_cells = [
                cell for cell in all_cells if cell not in candidate_obstacles
            ]

            if len(free_cells) < self.n_enemies + 1:
                continue

            # Vérifier que toutes les cases libres appartiennent au même
            # composant : aucune zone ne doit être isolée par les murs.
            connectivity = self._grid_distances(free_cells[0], candidate_obstacles)
            if len(connectivity) != len(free_cells):
                continue

            # Link ne démarre pas dans une impasse : au moins 2 sorties.
            player_candidates = [
                cell for cell in free_cells
                if len(self._grid_neighbors(cell, candidate_obstacles))
                >= self.min_player_exits
            ]

            if not player_candidates:
                continue

            # Essayer les départs dans un ordre aléatoire reproductible.
            player_order = self.np_random.permutation(len(player_candidates))

            for player_index in player_order:
                player_start = player_candidates[int(player_index)]
                distances_from_player = self._grid_distances(
                    player_start, candidate_obstacles
                )

                # Les ennemis ne doivent pas apparaître immédiatement au
                # contact de Link et doivent avoir au moins une sortie.
                enemy_candidates = [
                    cell for cell in free_cells
                    if cell != player_start
                    and distances_from_player.get(cell, -1) >= self.min_enemy_distance
                    and len(self._grid_neighbors(cell, candidate_obstacles)) >= 1
                ]

                if len(enemy_candidates) < self.n_enemies:
                    continue

                enemy_order = self.np_random.permutation(len(enemy_candidates))
                selected_enemies = []
                distance_maps = {}

                # Placer les ennemis à une distance minimale les uns des autres.
                for candidate_index in enemy_order:
                    candidate = enemy_candidates[int(candidate_index)]

                    if candidate not in distance_maps:
                        distance_maps[candidate] = self._grid_distances(
                            candidate, candidate_obstacles
                        )

                    separated = all(
                        distance_maps[candidate].get(other, -1)
                        >= self.min_enemy_separation
                        for other in selected_enemies
                    )

                    if separated:
                        selected_enemies.append(candidate)

                    if len(selected_enemies) == self.n_enemies:
                        break

                if len(selected_enemies) != self.n_enemies:
                    continue

                # Vérifier que chaque ennemi conserve un chemin vers Link
                # lorsque les autres ennemis occupent leur case de départ.
                paths_exist = True
                for enemy_index, enemy_cell in enumerate(selected_enemies):
                    other_enemy_cells = {
                        cell for j, cell in enumerate(selected_enemies)
                        if j != enemy_index
                    }
                    blocked = candidate_obstacles | other_enemy_cells
                    reachable = self._grid_distances(enemy_cell, blocked)

                    if player_start not in reachable:
                        paths_exist = False
                        break

                if not paths_exist:
                    continue

                # Layout validé : appliquer la nouvelle arène.
                self.obstacles = set(candidate_obstacles)
                self.player_pos = np.array(player_start, dtype=np.int32)
                self.enemy_positions = [
                    np.array(cell, dtype=np.int32)
                    for cell in selected_enemies
                ]
                return

        raise RuntimeError(
            "Impossible de générer une arène valide après "
            f"{self.max_layout_attempts} tentatives. Réduis le nombre "
            "d'obstacles ou les distances minimales."
        )

    # ------------------------------------------------------------------
    # Recherche de chemin BFS utilisée pendant le combat
    # ------------------------------------------------------------------

    def _find_path(self, start, goal, blocked_cells=None):
        start = tuple(int(v) for v in start)
        goal = tuple(int(v) for v in goal)

        if start == goal:
            return [start]

        blocked = set(self.obstacles)
        if blocked_cells is not None:
            blocked.update(blocked_cells)

        blocked.discard(start)
        blocked.discard(goal)

        queue = deque([start])
        previous = {start: None}

        while queue and goal not in previous:
            current = queue.popleft()

            for next_cell in self._grid_neighbors(current, blocked):
                if next_cell in previous:
                    continue

                previous[next_cell] = current
                queue.append(next_cell)

        if goal not in previous:
            return []

        path = []
        current = goal
        while current is not None:
            path.append(current)
            current = previous[current]

        path.reverse()
        return path

    # ------------------------------------------------------------------
    # Distances et proximité
    # ------------------------------------------------------------------

    def _distance_to_enemy(self, enemy_index):
        blocked = {
            tuple(int(v) for v in self.enemy_positions[i])
            for i in range(self.n_enemies)
            if i != enemy_index and self.enemy_hps[i] > 0
        }

        path = self._find_path(
            self.player_pos,
            self.enemy_positions[enemy_index],
            blocked,
        )
        if not path:
            return self.grid_size * self.grid_size + 1

        return len(path) - 1

    def _distance(self):
        distances = [
            self._distance_to_enemy(i)
            for i in range(self.n_enemies)
            if self.enemy_hps[i] > 0
        ]
        return min(distances) if distances else 0

    def _is_adjacent_to(self, enemy_pos):
        return int(np.abs(self.player_pos - enemy_pos).sum()) == 1

    def _adjacent_enemy_indices(self):
        return [
            i for i in range(self.n_enemies)
            if self.enemy_hps[i] > 0
            and self._is_adjacent_to(self.enemy_positions[i])
        ]

    def _is_adjacent(self):
        return bool(self._adjacent_enemy_indices())

    # ------------------------------------------------------------------
    # Déplacement d'un ennemi selon sa vitesse
    # ------------------------------------------------------------------

    def _move_enemy_towards_player(self, enemy_index):
        """Avance un ennemi vers Link, sans entrer sur sa case."""
        if self.enemy_hps[enemy_index] <= 0:
            return 0

        enemy_pos = self.enemy_positions[enemy_index]
        if self._is_adjacent_to(enemy_pos):
            return 0

        blocked = {
            tuple(int(v) for v in self.enemy_positions[i])
            for i in range(self.n_enemies)
            if i != enemy_index and self.enemy_hps[i] > 0
        }

        path = self._find_path(enemy_pos, self.player_pos, blocked)

        # Garder au moins une case entre l'ennemi et Link.
        if len(path) <= 2:
            return 0

        available_steps = len(path) - 2
        speed = self.enemy_types[enemy_index]["speed"]
        steps_to_move = min(speed, available_steps)

        if steps_to_move <= 0:
            return 0

        self.enemy_positions[enemy_index] = np.array(
            path[steps_to_move], dtype=np.int32
        )
        return steps_to_move

    # ------------------------------------------------------------------
    # Action Masking
    # ------------------------------------------------------------------

    def action_masks(self):
        masks = np.zeros(5, dtype=bool)

        occupied_cells = {
            tuple(int(v) for v in self.enemy_positions[i])
            for i in range(self.n_enemies)
            if self.enemy_hps[i] > 0
        }

        for action, delta in self.action_deltas.items():
            candidate = self.player_pos + delta
            x, y = int(candidate[0]), int(candidate[1])
            cell = (x, y)

            masks[action] = (
                0 <= x < self.grid_size
                and 0 <= y < self.grid_size
                and cell not in self.obstacles
                and cell not in occupied_cells
            )

        masks[4] = self._is_adjacent()

        # Si Link est complètement bloqué et n'est adjacent à personne,
        # l'attaque reste une action sans effet qui permet de faire avancer le tour.
        if not masks.any():
            masks[4] = True

        return masks

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_obs(self):
        max_coord = self.grid_size - 1
        obs = [
            float(self.player_pos[0] / max_coord),
            float(self.player_pos[1] / max_coord),
        ]

        for position in self.enemy_positions:
            obs.extend([
                float(position[0] / max_coord),
                float(position[1] / max_coord),
            ])

        # Carte binaire des obstacles
        # 1 = obstacle, 0 = case libre

        obstacle_map = [
            1.0 if (x, y) in self.obstacles else 0.0
            for x in range(self.grid_size)
            for y in range(self.grid_size)
        ]

        obs.extend(obstacle_map)

        obs.append(float(self.player_hp / self.player_max_hp))

        for i, hp in enumerate(self.enemy_hps):
            obs.append(float(hp / self.enemy_max_hps[i]))

        for config in self.enemy_types:
            obs.extend(self.TYPE_ENCODING[config["name"]])

        return np.asarray(obs, dtype=np.float32)

    # ------------------------------------------------------------------
    # Cases accessibles
    # ------------------------------------------------------------------

    def _get_reachable_cells(self):
        start = tuple(int(v) for v in self.player_pos)
        distances = self._grid_distances(start, self.obstacles)
        return sorted(cell for cell in distances if cell != start)

    # ------------------------------------------------------------------
    # Réinitialisation
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.player_hp = self.player_max_hp
        self.enemy_hps = self.enemy_max_hps.copy()
        self.steps = 0

        if self.randomize_layout:
            self._generate_random_layout()
        else:
            self.obstacles = set(self.base_obstacles)
            self.player_pos = np.array([0, 0], dtype=np.int32)

            if tuple(self.player_pos) in self.obstacles:
                raise ValueError("La position initiale de Link est un obstacle.")

            reachable_cells = self._get_reachable_cells()
            if len(reachable_cells) < self.n_enemies:
                raise ValueError(
                    "Pas assez de cases accessibles pour placer les ennemis."
                )

            selected_indices = self.np_random.choice(
                len(reachable_cells),
                size=self.n_enemies,
                replace=False,
            )
            selected_cells = [reachable_cells[int(i)] for i in selected_indices]
            self.enemy_positions = [
                np.array(cell, dtype=np.int32) for cell in selected_cells
            ]

        observation = self._get_obs()
        info = {
            "player_hp": self.player_hp,
            "enemy_hps": self.enemy_hps.copy(),
            "enemy_types": [config["name"] for config in self.enemy_types],
            "enemy_positions": [
                tuple(int(v) for v in pos) for pos in self.enemy_positions
            ],
            "player_pos": tuple(int(v) for v in self.player_pos),
            "obstacles": sorted(self.obstacles),
            "success": False,
        }
        return observation, info

    # ------------------------------------------------------------------
    # Tour de Link et des ennemis
    # ------------------------------------------------------------------

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Action invalide : {action}")
        action = int(action)

        if self.player_hp <= 0 or not any(hp > 0 for hp in self.enemy_hps):
            raise RuntimeError(
                "L'épisode est terminé. Appelle reset() avant step()."
            )

        old_distance = self._distance()

        # Mémoriser quels ennemis étaient adjacents avant l'action de Link.
        adjacent_before = [
            self._is_adjacent_to(self.enemy_positions[i])
            if self.enemy_hps[i] > 0 else False
            for i in range(self.n_enemies)
        ]

        reward = -0.01
        kills = 0
        healed = 0

        # A. Action de Link
        if action in self.action_deltas:
            delta = self.action_deltas[action]
            candidate = self.player_pos + delta
            x, y = int(candidate[0]), int(candidate[1])
            cell = (x, y)

            occupied = {
                tuple(int(v) for v in self.enemy_positions[i])
                for i in range(self.n_enemies)
                if self.enemy_hps[i] > 0
            }

            if (
                0 <= x < self.grid_size
                and 0 <= y < self.grid_size
                and cell not in self.obstacles
                and cell not in occupied
            ):
                self.player_pos = candidate.astype(np.int32)
                new_distance = self._distance()
                reward += 0.05 * (old_distance - new_distance)
            else:
                reward -= 0.05

        else:
            # Attaquer l'ennemi adjacent ayant le moins de PV.
            targets = self._adjacent_enemy_indices()
            if targets:
                target_index = min(
                    targets,
                    key=lambda i: (self.enemy_hps[i], i),
                )
                self.enemy_hps[target_index] -= 1
                reward += 0.5

                if self.enemy_hps[target_index] <= 0:
                    kills += 1
                    reward += 2.0

                    old_hp = self.player_hp
                    self.player_hp = min(
                        self.player_max_hp,
                        self.player_hp + self.heal_on_kill,
                    )
                    healed += self.player_hp - old_hp
            else:
                reward -= 0.05

        # B. Tour des ennemis.
        enemy_moves = 0
        enemy_attacks = 0

        for i in range(self.n_enemies):
            if self.player_hp <= 0:
                break
            if self.enemy_hps[i] <= 0:
                continue

            adjacent_now = self._is_adjacent_to(self.enemy_positions[i])

            # Un ennemi attaque s'il était déjà adjacent au début du tour
            # et qu'il est toujours adjacent après l'action de Link.
            if adjacent_before[i] and adjacent_now:
                damage = self.enemy_types[i]["damage"]
                self.player_hp = max(0, self.player_hp - damage)
                reward -= 0.25 * damage
                enemy_attacks += 1

                if self.player_hp <= 0:
                    reward -= 2.0

            # Sinon, s'il est encore à distance, il poursuit Link.
            elif not adjacent_now:
                moved_cells = self._move_enemy_towards_player(i)
                enemy_moves += moved_cells

        # C. Fin de l'épisode.
        self.steps += 1
        remaining_enemies = sum(1 for hp in self.enemy_hps if hp > 0)
        success = remaining_enemies == 0

        terminated = success or self.player_hp <= 0
        truncated = self.steps >= self.max_steps and not terminated

        observation = self._get_obs()
        info = {
            "player_hp": self.player_hp,
            "enemy_hps": self.enemy_hps.copy(),
            "enemy_types": [config["name"] for config in self.enemy_types],
            "enemy_positions": [
                tuple(int(v) for v in pos) for pos in self.enemy_positions
            ],
            "remaining_enemies": remaining_enemies,
            "distance": self._distance(),
            "steps": self.steps,
            "success": success,
            "player_pos": tuple(int(v) for v in self.player_pos),
            "kills": kills,
            "healed": healed,
            "enemy_moves": enemy_moves,
            "enemy_attacks": enemy_attacks,
            "enemy_moved": enemy_moves > 0,
            "enemy_attacked": enemy_attacks > 0,
        }

        return observation, float(reward), terminated, truncated, info