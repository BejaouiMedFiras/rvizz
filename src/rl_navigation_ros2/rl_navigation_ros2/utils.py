"""
🛠️  UTILS MODULE
Fonctions utilitaires pour la navigation ROS2.
"""
import math
import numpy as np
from typing import List, Dict


def analyze_obstacles(lidar_ranges, lidar_max_range: float = 10.0) -> Dict:
    """
    Analyse une liste de distances laser et retourne un résumé
    directionnel : front, left, right, min_all.

    Parameters
    ----------
    lidar_ranges    : liste ou array de distances (m). Les inf/nan
                      sont remplacés par lidar_max_range.
    lidar_max_range : portée maximale du lidar (m).

    Returns
    -------
    dict avec les clés :
      front, left, right, min_all : distances minimales (m)
      obstacle_detected           : bool — obstacle < 0.8 m
      front_clear, left_clear, right_clear : bool
    """
    if lidar_ranges is None or len(lidar_ranges) < 10:
        return {
            'front': lidar_max_range,
            'left':  lidar_max_range,
            'right': lidar_max_range,
            'min_all': lidar_max_range,
            'obstacle_detected': False,
            'front_clear': True,
            'left_clear':  True,
            'right_clear': True,
        }

    clean = np.array(lidar_ranges, dtype=np.float32)
    clean = np.where(np.isinf(clean) | np.isnan(clean),
                     lidar_max_range, clean)
    clean = np.clip(clean, 0.0, lidar_max_range)

    n = len(clean)
    s = max(1, n // 8)

    # Secteur avant : centre du scan (±s échantillons)
    front_idx = slice(max(0, n // 2 - s), min(n, n // 2 + s))
    left_idx  = slice(0, n // 3)
    right_idx = slice(2 * n // 3, n)

    mf = float(clean[front_idx].min()) if len(clean[front_idx]) else lidar_max_range
    ml = float(clean[left_idx].min())  if len(clean[left_idx])  else lidar_max_range
    mr = float(clean[right_idx].min()) if len(clean[right_idx]) else lidar_max_range
    ma = float(clean.min())

    return {
        'front':             mf,
        'left':              ml,
        'right':             mr,
        'min_all':           ma,
        'obstacle_detected': ma < 0.8,
        'front_clear':       mf > 1.0,
        'left_clear':        ml > 1.0,
        'right_clear':       mr > 1.0,
    }
