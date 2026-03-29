"""
📡 STATE EXTRACTOR MODULE
Construit le vecteur d'état 42D à partir des capteurs ROS2.
36 secteurs lidar + 6 scalaires (dist, sin/cos angle, v_lin, v_ang, free_ratio).
"""
import math
import numpy as np


class StateExtractor:
    N_SECTORS     = 36
    MAX_GOAL_DIST = 30.0

    def __init__(self, lidar_max_range: float = 10.0):
        self.MAX_LIDAR_RANGE = lidar_max_range
        self.state_dim       = self.N_SECTORS + 6   # 42

    def extract(self,
                lidar_ranges,
                robot_x: float, robot_y: float, robot_yaw: float,
                goal_x: float,  goal_y: float,
                v_lin: float,   v_ang: float,
                occupancy_grid) -> np.ndarray:

        state = np.zeros(self.state_dim, dtype=np.float32)

        # ── 36 secteurs lidar (log-normalisés) ─────────────────────────────
        n = len(lidar_ranges) if lidar_ranges is not None else 0
        if n > 0:
            step = max(1, n // self.N_SECTORS)
            for s in range(self.N_SECTORS):
                sector = lidar_ranges[s * step: min((s + 1) * step, n)]
                clean  = [r for r in sector
                          if not (math.isinf(r) or math.isnan(r))]
                raw    = min(
                    min(clean) if clean else self.MAX_LIDAR_RANGE,
                    self.MAX_LIDAR_RANGE)
                state[s] = (math.log1p(raw)
                            / math.log1p(self.MAX_LIDAR_RANGE))

        # ── 6 scalaires ─────────────────────────────────────────────────────
        dx   = goal_x - robot_x
        dy   = goal_y - robot_y
        dist = math.sqrt(dx * dx + dy * dy)

        angle_to_goal = math.atan2(dy, dx) - robot_yaw
        # Normalisation dans [-π, π]
        angle_to_goal = (angle_to_goal + math.pi) % (2 * math.pi) - math.pi

        state[36] = min(dist / self.MAX_GOAL_DIST, 1.0)
        state[37] = math.sin(angle_to_goal)
        state[38] = math.cos(angle_to_goal)
        state[39] = float(np.clip(v_lin / 1.5, -1.0, 1.0))
        state[40] = float(np.clip(v_ang / 2.0, -1.0, 1.0))

        # Ratio de cellules libres autour du robot
        gx, gy = occupancy_grid.world_to_grid(robot_x, robot_y)
        radius = 10
        x0 = max(0, gx - radius); x1 = min(occupancy_grid.size, gx + radius)
        y0 = max(0, gy - radius); y1 = min(occupancy_grid.size, gy + radius)
        free_count = sum(
            1
            for px in range(x0, x1)
            for py in range(y0, y1)
            if not occupancy_grid.is_occupied(px, py)
        )
        total_c = max((x1 - x0) * (y1 - y0), 1)
        state[41] = free_count / total_c

        return state
