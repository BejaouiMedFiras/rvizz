"""
🎯 REWARD SHAPING MODULE
Calcul de la récompense composite pour la navigation RL.
"""
import numpy as np
from rl_navigation_ros2.curriculum import CurriculumManager


class RewardCalculator:
    GOAL_REWARD    =  50.0
    COLLISION_BASE = -10.0
    DANGER_DIST    =   0.5
    SMOOTH_BONUS   =   0.05

    def __init__(self, curriculum: CurriculumManager):
        self.curriculum    = curriculum
        self.prev_distance = None
        self.prev_action   = np.zeros(2, dtype=np.float32)

    def reset(self, initial_dist: float):
        """Appeler au début de chaque épisode."""
        self.prev_distance = initial_dist
        self.prev_action   = np.zeros(2, dtype=np.float32)

    def compute(self, dist_to_goal: float, obs_info: dict,
                action: np.ndarray,
                reached: bool = False,
                new_cells: int = 0,
                step: int = 0) -> float:
        r   = 0.0
        cfg = self.curriculum.cfg

        # Récompense de progression vers la cible
        if self.prev_distance is not None:
            r += (self.prev_distance - dist_to_goal) * 5.0
        self.prev_distance = dist_to_goal

        # Récompense d'arrivée
        if reached:
            r += self.GOAL_REWARD

        # Pénalité d'obstacle
        min_obs = obs_info.get('min_all', 10.0)
        if min_obs < self.DANGER_DIST:
            r += self.COLLISION_BASE * cfg['obs_penalty']
        elif min_obs < 1.0:
            r -= (1.0 - min_obs) * 0.5 * cfg['obs_penalty']

        # Pénalité de pas
        r -= cfg['step_penalty']

        # Bonus d'exploration
        r += new_cells * 0.1

        # Bonus de régularité des actions
        r -= float(np.abs(action - self.prev_action).mean()) * self.SMOOTH_BONUS
        self.prev_action = action.copy()

        return float(np.clip(r, -20.0, 60.0))
