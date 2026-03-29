"""
🗺️  MAP MASTERY — Suivi de la maîtrise de la carte
Enregistre les visites, collisions et succès sur une grille 2D.
Permet d'identifier les zones bien/mal explorées.
"""
import numpy as np


class MapMastery:
    """
    Carte de maîtrise 2D : visites, collisions, succès.
    Décroissance exponentielle pour valoriser l'exploration récente.
    """

    def __init__(self, grid_size: int = 1000, resolution: float = 0.1,
                 decay: float = 0.9995):
        self.size       = grid_size
        self.resolution = resolution
        self.decay      = decay
        self.visit_map   = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.coll_map    = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.success_map = np.zeros((grid_size, grid_size), dtype=np.float32)

    def _to_grid(self, wx: float, wy: float):
        cx = self.size // 2
        gx = np.clip(int(cx + wx / self.resolution), 0, self.size - 1)
        gy = np.clip(int(cx + wy / self.resolution), 0, self.size - 1)
        return gx, gy

    def record_visit(self, wx: float, wy: float):
        gx, gy = self._to_grid(wx, wy)
        self.visit_map[gx, gy] += 1.0

    def record_collision(self, wx: float, wy: float):
        gx, gy = self._to_grid(wx, wy)
        self.coll_map[gx, gy] += 1.0

    def record_success(self, wx: float, wy: float):
        gx, gy = self._to_grid(wx, wy)
        self.success_map[gx, gy] += 1.0

    def apply_decay(self):
        self.visit_map   *= self.decay
        self.coll_map    *= self.decay
        self.success_map *= self.decay

    def mastery_score(self) -> float:
        visited = np.sum(self.visit_map > 0.5)
        total   = self.size ** 2
        success = np.sum(self.success_map > 0.5)
        return float(0.6 * (visited / total) + 0.4 * (success / max(visited, 1)))

    def get_stats(self) -> dict:
        return {
            'mastery':    self.mastery_score(),
            'visited':    int(np.sum(self.visit_map > 0.5)),
            'collisions': int(self.coll_map.sum()),
            'successes':  int(self.success_map.sum()),
        }
