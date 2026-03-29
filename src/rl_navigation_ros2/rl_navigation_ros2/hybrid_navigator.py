"""
🚗 HYBRID NAVIGATOR MODULE — RL + A* (ROS2 version)
Navigateur hybride corrigé pour ROS2 :
  • Retourne (v_lin, v_ang) au lieu de vitesses de roue
  • Pas de dépendance Webots
  • Filtre EMA sur cmd_vel
  • Récupération de blocage intelligente
"""
import math
import numpy as np

from rl_navigation_ros2.rl_agent import PPOAgent
from rl_navigation_ros2.astar    import AStarPlanner


class HybridNavigator:
    """
    Navigateur hybride RL + A* pour ROS2.
    Bascule entre :
      • RL pur quand la confiance est suffisante et la voie est libre
      • A* (suivi de chemin) sinon
    Retourne des vitesses (v_lin m/s, v_ang rad/s) directement
    compatibles avec geometry_msgs/Twist.
    """

    ANGLE_DEADZONE = 0.04       # rad — zone morte angulaire
    GOAL_REACHED   = 0.35       # m   — distance d'arrivée

    def __init__(self, ppo_agent: PPOAgent, astar: AStarPlanner,
                 max_lin: float = 0.9, max_ang: float = 1.2):
        self.ppo     = ppo_agent
        self.astar   = astar
        self.max_lin = max_lin
        self.max_ang = max_ang

        self.current_path   = []
        self.path_index     = 0
        self.last_replan    = 0
        self.goal_pos       = None

        # Anti-blocage
        self._stuck_counter      = 0
        self._last_pos           = None
        self._recovery_mode      = False
        self._recovery_steps     = 0
        self._recovery_dir       = 1.0
        self._recovery_attempts  = 0

        # Confiance RL (0→1 au fil des updates)
        self.rl_confidence = 0.0

        # Filtre EMA sur cmd_vel
        self._vel_alpha  = 0.25
        self._vl_filt    = 0.0
        self._va_filt    = 0.0

        self.replan_delay    = 80
        self.stuck_threshold = 40
        self.move_threshold  = 0.02

    # ── API principale ───────────────────────────────────────────────────────

    def navigate(self, state: np.ndarray,
                 x: float, y: float, yaw: float,
                 goal_x: float, goal_y: float,
                 obs_info: dict, step_count: int):
        """
        Calcule la commande de vitesse.

        Returns
        -------
        v_lin : float       vitesse linéaire  (m/s)
        v_ang : float       vitesse angulaire (rad/s)
        action : ndarray    action RL brute (pour le buffer)
        log_prob : float
        value    : float
        reached  : bool     True si la cible est atteinte
        """
        self._update_confidence()

        dist = math.hypot(goal_x - x, goal_y - y)

        # Détection de blocage
        if self._last_pos is not None:
            moved = math.hypot(x - self._last_pos[0], y - self._last_pos[1])
            self._stuck_counter = (self._stuck_counter + 1
                                   if moved < self.move_threshold else 0)
        self._last_pos = (x, y)

        # Cible atteinte
        if dist < self.GOAL_REACHED:
            self._apply_filter(0.0, 0.0)
            return self._vl_filt, self._va_filt, np.zeros(2), 0.0, 0.0, True

        # Mode récupération (blocage)
        if self._stuck_counter >= self.stuck_threshold:
            return self._recovery(x, y, yaw, obs_info, step_count)

        # Action RL
        action, log_prob, value = self.ppo.act(state)
        v_lin_rl = ((float(action[0]) + 1.0) / 2.0) * self.max_lin
        v_ang_rl =  float(action[1]) * self.max_ang

        front_blocked = obs_info.get('front', 10.0) < 0.6
        use_rl        = (self.rl_confidence >= 0.6 and not front_blocked)

        if use_rl:
            v_lin, v_ang = self._apply_rl_obstacle(v_lin_rl, v_ang_rl, obs_info)
        else:
            v_lin, v_ang = self._astar_control(
                x, y, yaw, goal_x, goal_y, obs_info,
                step_count, v_lin_rl, v_ang_rl)

        self._apply_filter(v_lin, v_ang)
        return self._vl_filt, self._va_filt, action, log_prob, value, False

    # ── Obstacles RL ─────────────────────────────────────────────────────────

    def _apply_rl_obstacle(self, v_lin, v_ang, obs):
        min_dist = obs.get('min_all', 10.0)
        front    = obs.get('front',  10.0)
        if front < 0.6:
            v_lin = 0.0
            v_ang = self._choose_turn_dir(obs) * self.max_ang
        elif min_dist < 1.0:
            v_lin *= (0.3 + 0.7 * (min_dist / 1.0))
        return max(0.0, v_lin), v_ang

    # ── Suivi A* ─────────────────────────────────────────────────────────────

    def _astar_control(self, x, y, yaw, goal_x, goal_y, obs, step_count,
                       v_lin_rl, v_ang_rl):
        need_replan = (
            self.goal_pos != (goal_x, goal_y)
            or not self.current_path
            or (step_count - self.last_replan) > self.replan_delay
        )
        if need_replan:
            self.goal_pos    = (goal_x, goal_y)
            self.last_replan = step_count
            new_path = self.astar.plan_path((x, y), (goal_x, goal_y))
            if new_path and len(new_path) > 1:
                self.current_path = new_path
                self.path_index   = 0
            else:
                return self._apply_rl_obstacle(v_lin_rl, v_ang_rl, obs)

        if not self.current_path:
            return self._apply_rl_obstacle(v_lin_rl, v_ang_rl, obs)

        return self._follow_path(x, y, yaw, obs)

    def _follow_path(self, x, y, yaw, obs):
        LOOKAHEAD_MIN = 0.4
        LOOKAHEAD_MAX = 1.2

        if not self.current_path or self.path_index >= len(self.current_path):
            return 0.05, 0.0

        # Avancer l'index jusqu'au waypoint pertinent
        while self.path_index < len(self.current_path) - 1:
            tx, ty = self.current_path[self.path_index]
            if math.hypot(tx - x, ty - y) > 0.25:
                break
            self.path_index += 1

        # Lookahead dynamique
        lookahead_dist = min(
            LOOKAHEAD_MIN + self.rl_confidence * LOOKAHEAD_MAX, LOOKAHEAD_MAX)
        target_idx = self.path_index
        for i in range(self.path_index, len(self.current_path)):
            d = math.hypot(self.current_path[i][0] - x,
                           self.current_path[i][1] - y)
            if d >= lookahead_dist:
                target_idx = i
                break
        else:
            target_idx = len(self.current_path) - 1

        tx, ty = self.current_path[target_idx]
        dx, dy  = tx - x, ty - y
        d       = math.hypot(dx, dy)

        desired = math.atan2(dy, dx)
        err     = (desired - yaw + math.pi) % (2 * math.pi) - math.pi

        if abs(err) < self.ANGLE_DEADZONE:
            v_ang = 0.0
        else:
            v_ang = float(np.clip(err * 1.0, -self.max_ang, self.max_ang))

        angle_factor = max(0.0, 1.0 - abs(err) / math.pi)
        dist_factor  = min(1.0, d / 1.5)
        v_lin = self.max_lin * angle_factor * dist_factor

        min_obs = obs.get('min_all', 10.0)
        front   = obs.get('front',  10.0)
        if front < 0.6:
            v_lin = 0.0
            v_ang = self._choose_turn_dir(obs) * self.max_ang
        elif min_obs < 1.0:
            v_lin *= (min_obs / 1.0)

        return max(0.0, v_lin), v_ang

    # ── Récupération de blocage ──────────────────────────────────────────────

    def _recovery(self, x, y, yaw, obs, step_count):
        front = obs.get('front', 10.0)

        if not self._recovery_mode:
            if self._recovery_attempts >= 5:
                print('⚠️  Trop de tentatives — replanification forcée')
                self._recovery_attempts = 0
                self._stuck_counter     = 0
                self.last_replan = step_count - self.replan_delay
                self._apply_filter(0.0, 0.0)
                return self._vl_filt, self._va_filt, np.zeros(2), 0.0, 0.0, False

            self._recovery_mode    = True
            self._recovery_steps   = 0
            self._recovery_dir     = self._choose_turn_dir(obs)
            self._recovery_attempts += 1
            side = 'gauche' if self._recovery_dir > 0 else 'droite'
            print(f'⚠️  Récupération #{self._recovery_attempts} — rotation {side}')

        # Sortie si dégagé
        if front > 0.8:
            self._recovery_mode    = False
            self._stuck_counter    = 0
            self._recovery_attempts = 0
            self.last_replan = step_count - self.replan_delay
            print('✅ Récupération terminée')
            self._apply_filter(0.3, 0.0)
            return self._vl_filt, self._va_filt, np.zeros(2), 0.0, 0.0, False

        self._recovery_steps += 1
        if self._recovery_steps >= 30:
            print('⚠️  Récupération interrompue')
            self._recovery_mode  = False
            self._stuck_counter  = 0
            self.last_replan = step_count - self.replan_delay
            self._apply_filter(0.0, 0.0)
            return self._vl_filt, self._va_filt, np.zeros(2), 0.0, 0.0, False

        v_ang = self._recovery_dir * self.max_ang * 0.8
        self._apply_filter(0.0, v_ang)
        dummy = np.array([0.0, float(self._recovery_dir)], dtype=np.float32)
        return self._vl_filt, self._va_filt, dummy, 0.0, 0.0, False

    # ── Utilitaires ──────────────────────────────────────────────────────────

    def _update_confidence(self):
        n = self.ppo.update_count
        self.rl_confidence = 1.0 / (1.0 + math.exp(-(n - 20) / 10.0))

    def _apply_filter(self, v_lin: float, v_ang: float):
        a = self._vel_alpha
        self._vl_filt = a * v_lin + (1 - a) * self._vl_filt
        self._va_filt = a * v_ang + (1 - a) * self._va_filt

    @staticmethod
    def _choose_turn_dir(obs) -> float:
        left  = obs.get('left',  10.0)
        right = obs.get('right', 10.0)
        return 1.0 if left >= right else -1.0
