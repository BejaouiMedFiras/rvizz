"""
🔍 A* PLANNER MODULE
Planificateur de chemin A* avec inflation d'obstacles.
"""
import heapq
import math


class AStarPlanner:
    """
    Planificateur A* sur la grille d'occupation locale.
    Paramètres :
      inflation : rayon de gonflement des obstacles (cellules)
    """

    def __init__(self, occupancy_grid, inflation: int = 2):
        self.grid       = occupancy_grid
        self.resolution = occupancy_grid.resolution
        self.inflation  = inflation

    def plan_path(self, start_world, goal_world):
        """
        Planifie un chemin entre deux points monde.
        Retourne une liste de coordonnées monde [(x,y), ...] ou None.
        """
        sg = self.grid.world_to_grid(*start_world)
        gg = self.grid.world_to_grid(*goal_world)

        if not self.grid.is_valid(*gg):
            return None

        # Si la cible est dans un obstacle, chercher le voisin le plus proche
        if self._is_inflated(*gg):
            gg = self._find_free_neighbor(gg) or gg

        open_set = []
        heapq.heappush(open_set, (0.0, sg))
        came_from = {}
        g_score   = {sg: 0.0}

        while open_set:
            _, cur = heapq.heappop(open_set)
            if self._h(cur, gg) < 2:
                return self._reconstruct(came_from, cur, sg)

            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0),
                           (1, 1), (1, -1), (-1, 1), (-1, -1)]:
                nb = (cur[0] + dx, cur[1] + dy)
                if not self.grid.is_valid(*nb) or self._is_inflated(*nb):
                    continue
                tg = g_score.get(cur, 0.0) + math.sqrt(dx * dx + dy * dy)
                if tg < g_score.get(nb, float('inf')):
                    came_from[nb] = cur
                    g_score[nb]   = tg
                    heapq.heappush(open_set, (tg + self._h(nb, gg), nb))
        return None

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _is_inflated(self, gx: int, gy: int) -> bool:
        for dx in range(-self.inflation, self.inflation + 1):
            for dy in range(-self.inflation, self.inflation + 1):
                nx, ny = gx + dx, gy + dy
                if (self.grid.is_valid(nx, ny)
                        and self.grid.is_occupied(nx, ny)):
                    return True
        return False

    def _find_free_neighbor(self, gc, radius: int = 8):
        for r in range(1, radius + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    nx, ny = gc[0] + dx, gc[1] + dy
                    if (self.grid.is_valid(nx, ny)
                            and not self._is_inflated(nx, ny)):
                        return (nx, ny)
        return None

    @staticmethod
    def _h(a, b) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    def _reconstruct(self, came_from: dict, cur, start):
        path = [cur]
        while cur in came_from:
            cur = came_from[cur]
            path.append(cur)
        path.reverse()
        # Décimation : 1 waypoint sur 3 + dernier
        decimated = path[::3]
        if path[-1] not in decimated:
            decimated.append(path[-1])
        return [self.grid.grid_to_world(*p) for p in decimated]
