"""
🗺️  GRID MAP MODULE
Grille d'occupation 2D pour le SLAM embarqué.
Probabilités dans [0,1] : 0.02=libre | 0.50=inconnu | 0.98=occupé
"""
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class GridCell:
    x: int
    y: int
    occupancy: float = 0.5
    visited: bool = False
    last_update: float = 0.0


class LocalOccupancyGrid:
    """
    Grille d'occupation 2D pour le SLAM.
    Nommée LocalOccupancyGrid pour éviter le conflit avec nav_msgs/OccupancyGrid.

    Système de coordonnées :
      • L'origine monde (0,0) est au centre de la grille.
      • Coordonnées monde en mètres.
      • Indices de grille : entiers dans [0, size[.
    """

    def __init__(self, resolution: float = 0.1, size: int = 1000):
        self.resolution = resolution
        self.size       = size
        self.origin_x   = size // 2
        self.origin_y   = size // 2
        # Liste de listes pour compatibilité pickle
        self.grid = [[GridCell(x, y) for y in range(size)] for x in range(size)]

    # ── Conversions coordonnées ─────────────────────────────────────────────

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convertit des coordonnées monde (m) en indices de grille."""
        gx = int(x / self.resolution) + self.origin_x
        gy = int(y / self.resolution) + self.origin_y
        return gx, gy

    def grid_to_world(self, grid_x: int, grid_y: int) -> Tuple[float, float]:
        """Convertit des indices de grille en coordonnées monde (m)."""
        x = (grid_x - self.origin_x) * self.resolution
        y = (grid_y - self.origin_y) * self.resolution
        return x, y

    # ── Validité et état ────────────────────────────────────────────────────

    def is_valid(self, grid_x: int, grid_y: int) -> bool:
        return 0 <= grid_x < self.size and 0 <= grid_y < self.size

    def is_occupied(self, grid_x: int, grid_y: int,
                    threshold: float = 0.6) -> bool:
        if not self.is_valid(grid_x, grid_y):
            return True   # hors grille = obstacle par défaut
        return self.grid[grid_x][grid_y].occupancy > threshold

    # ── Mise à jour probabiliste ────────────────────────────────────────────

    def update_cell(self, grid_x: int, grid_y: int,
                    occupied: bool, timestamp: float) -> None:
        """
        Mise à jour probabiliste (modèle logit simplifié) :
          occupied=True  → +0.30 (clippé à 0.98)
          occupied=False → −0.20 (clippé à 0.02)
        """
        if not self.is_valid(grid_x, grid_y):
            return
        cell = self.grid[grid_x][grid_y]
        if occupied:
            cell.occupancy = min(0.98, cell.occupancy + 0.30)
        else:
            cell.occupancy = max(0.02, cell.occupancy - 0.20)
        cell.visited     = True
        cell.last_update = timestamp
