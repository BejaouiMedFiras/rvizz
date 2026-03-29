#!/usr/bin/env python3
"""
🤖 ROBOT NODE — Nœud principal ROS2 de navigation par Deep RL (PPO)
Souscrit  : /scan, /odom, /goal_pose
Publie    : /cmd_vel, /occupancy_grid, /path_markers, /rl_status
"""

import math
import os
import pickle
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

# Messages ROS2
from geometry_msgs.msg import Point, Twist, PoseStamped
from nav_msgs.msg import Odometry
from nav_msgs.msg import OccupancyGrid as RosOccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf_transformations import euler_from_quaternion
from visualization_msgs.msg import Marker, MarkerArray

# Modules locaux
from rl_navigation_ros2.grid_map         import LocalOccupancyGrid
from rl_navigation_ros2.rl_agent         import PPOAgent
from rl_navigation_ros2.astar            import AStarPlanner
from rl_navigation_ros2.hybrid_navigator import HybridNavigator
from rl_navigation_ros2.state_extractor  import StateExtractor
from rl_navigation_ros2.reward           import RewardCalculator
from rl_navigation_ros2.curriculum       import CurriculumManager
from rl_navigation_ros2.map_mastery      import MapMastery
from rl_navigation_ros2.normalization    import RunningNormalization
from rl_navigation_ros2.utils            import analyze_obstacles


# ══════════════════════════════════════════════════════════════════════════════
# NŒUD PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

class RLNavigationNode(Node):

    def __init__(self):
        super().__init__('rl_navigation_node')

        # ── Paramètres ROS2 ──────────────────────────────────────────────────
        self.declare_parameter('max_linear_vel',  0.9)
        self.declare_parameter('max_angular_vel', 1.2)
        self.declare_parameter('lidar_max_range', 10.0)
        self.declare_parameter('map_resolution',  0.1)
        self.declare_parameter('map_size',        1000)
        self.declare_parameter('episode_max',     1200)
        self.declare_parameter('update_interval', 256)
        self.declare_parameter('state_dim',       42)
        self.declare_parameter('save_dir',        os.path.expanduser('~/.ros/rl_nav'))

        self.max_lin        = self.get_parameter('max_linear_vel').value
        self.max_ang        = self.get_parameter('max_angular_vel').value
        self.lidar_max_range = self.get_parameter('lidar_max_range').value
        self.map_res        = self.get_parameter('map_resolution').value
        self.map_size       = self.get_parameter('map_size').value
        self.episode_max    = self.get_parameter('episode_max').value
        self.update_interval = self.get_parameter('update_interval').value
        self.state_dim      = self.get_parameter('state_dim').value
        self.save_dir       = self.get_parameter('save_dir').value
        os.makedirs(self.save_dir, exist_ok=True)

        # ── QoS ─────────────────────────────────────────────────────────────
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5)

        # ── Souscripteurs ────────────────────────────────────────────────────
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, sensor_qos)
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10)
        self.goal_sub = self.create_subscription(
            PoseStamped, '/goal_pose', self.goal_callback, 10)

        # ── Publieurs ────────────────────────────────────────────────────────
        self.cmd_vel_pub  = self.create_publisher(Twist,       '/cmd_vel',       10)
        self.occ_pub      = self.create_publisher(RosOccupancyGrid, '/rl_map',   10)
        self.path_pub     = self.create_publisher(MarkerArray, '/path_markers',  10)
        self.status_pub   = self.create_publisher(String,      '/rl_status',     10)

        # ── Timer principal (50 Hz) ──────────────────────────────────────────
        self.timer = self.create_timer(0.02, self.control_loop)

        # ── Modules RL ───────────────────────────────────────────────────────
        self.grid       = LocalOccupancyGrid(
            resolution=self.map_res, size=self.map_size)
        self.ppo        = PPOAgent(state_dim=self.state_dim, action_dim=2)
        self.curriculum = CurriculumManager()
        self.mastery    = MapMastery(
            grid_size=self.map_size, resolution=self.map_res)
        self.extractor  = StateExtractor(
            lidar_max_range=self.lidar_max_range)
        self.normalizer = RunningNormalization(self.state_dim)
        self.reward_fn  = RewardCalculator(self.curriculum)
        self.astar      = AStarPlanner(self.grid, inflation=2)
        self.navigator  = HybridNavigator(
            self.ppo, self.astar,
            max_lin=self.max_lin, max_ang=self.max_ang)

        # ── Variables d'état ─────────────────────────────────────────────────
        self.x         = 0.0
        self.y         = 0.0
        self.yaw       = 0.0
        self.v_lin     = 0.0
        self.v_ang     = 0.0
        self.lidar_ranges = np.array([])
        self.target    = None
        self.step_count    = 0
        self.episode_steps = 0

        # ── Chargement des modèles ───────────────────────────────────────────
        self._load_models()

        self.get_logger().info(
            f'🚀 Navigation RL démarrée | save_dir={self.save_dir}')
        self.get_logger().info(
            f'   Curriculum : {self.curriculum.cfg["name"]}')

    # ─────────────────────────────────────────────────────────────────────────
    # CALLBACKS CAPTEURS
    # ─────────────────────────────────────────────────────────────────────────

    def scan_callback(self, msg: LaserScan):
        ranges = np.array(msg.ranges, dtype=np.float32)
        ranges = np.where(np.isinf(ranges) | np.isnan(ranges),
                          msg.range_max, ranges)
        self.lidar_ranges = ranges

    def odom_callback(self, msg: Odometry):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _, _, self.yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        self.v_lin = msg.twist.twist.linear.x
        self.v_ang = msg.twist.twist.angular.z

    def goal_callback(self, msg: PoseStamped):
        self.target = (msg.pose.position.x, msg.pose.position.y)
        self.reward_fn.reset(
            math.hypot(self.target[0] - self.x, self.target[1] - self.y))
        self.episode_steps = 0
        self.navigator.current_path = []
        self.navigator.goal_pos     = None
        self.get_logger().info(f'🎯 Nouvelle cible : {self.target}')

    # ─────────────────────────────────────────────────────────────────────────
    # BOUCLE DE CONTRÔLE
    # ─────────────────────────────────────────────────────────────────────────

    def control_loop(self):
        self.step_count    += 1
        self.episode_steps += 1

        if self.target is None:
            self._explore()
            return

        # SLAM
        new_cells = 0
        if self.step_count % 5 == 0:
            new_cells = self._update_slam()
            self.mastery.record_visit(self.x, self.y)

        if self.step_count % 500 == 0:
            self.mastery.apply_decay()

        # État
        state_raw  = self.extractor.extract(
            self.lidar_ranges,
            self.x, self.y, self.yaw,
            self.target[0], self.target[1],
            self.v_lin, self.v_ang,
            self.grid)
        state_norm = self.normalizer.update_and_normalize(state_raw)

        obs = analyze_obstacles(self.lidar_ranges, self.lidar_max_range)

        # Navigation
        v_lin, v_ang, action, log_prob, value, reached = self.navigator.navigate(
            state_norm, self.x, self.y, self.yaw,
            self.target[0], self.target[1],
            obs, self.step_count)

        self._publish_cmd_vel(v_lin, v_ang)

        # Récompense
        dist_to_goal = math.hypot(
            self.target[0] - self.x, self.target[1] - self.y)
        reward = self.reward_fn.compute(
            dist_to_goal, obs, action,
            reached=reached, new_cells=new_cells, step=self.episode_steps)

        if obs.get('min_all', 10.0) < 0.4:
            self.mastery.record_collision(self.x, self.y)

        # Fin d'épisode
        done = reached or (self.episode_steps >= self.episode_max)
        if reached:
            self.mastery.record_success(self.x, self.y)
            self.curriculum.on_success()
            self.get_logger().info(
                f'✅ Cible atteinte en {self.episode_steps} pas')
            self.target        = None
            self.episode_steps = 0
        elif done:
            self.curriculum.on_failure()
            self.get_logger().info(
                f'⏱️ Timeout ({self.episode_steps} pas)')
            self.episode_steps = 0

        # Buffer RL
        self.ppo.remember(state_norm, action, reward, value, log_prob,
                          float(done))

        # Update PPO
        if (self.step_count % self.update_interval == 0
                and len(self.ppo.buffer) >= self.ppo.batch_size):
            _, last_val = self.ppo.network.forward_both(
                state_norm.reshape(1, -1).astype(np.float32))
            loss = self.ppo.update(
                last_value=float(np.atleast_1d(last_val).squeeze()))
            if loss is not None:
                self.get_logger().debug(
                    f'Update #{self.ppo.update_count:04d} | '
                    f'Loss={loss:.5f} | '
                    f'RL={self.navigator.rl_confidence*100:.0f}%')

        # Publications périodiques
        if self.step_count % 20 == 0:
            self._publish_occupancy_grid()
            self._publish_path()

        if self.step_count % 100 == 0:
            self._publish_status()

        # Sauvegardes
        if self.step_count % 500 == 0:
            self._save_models()

    # ─────────────────────────────────────────────────────────────────────────
    # EXPLORATION (pas de cible)
    # ─────────────────────────────────────────────────────────────────────────

    def _explore(self):
        """Sélectionne une frontière non explorée comme cible."""
        sz = self.grid.size; step_g = max(1, sz // 30)
        cands = []
        for gx in range(0, sz, step_g):
            for gy in range(0, sz, step_g):
                if not self.grid.grid[gx][gy].visited:
                    for ndx, ndy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                        nx, ny = gx + ndx, gy + ndy
                        if (self.grid.is_valid(nx, ny)
                                and self.grid.grid[nx][ny].visited):
                            wx, wy = self.grid.grid_to_world(gx, gy)
                            cands.append(
                                (math.hypot(wx - self.x, wy - self.y),
                                 (wx, wy)))
                            break
        if cands:
            cands.sort()
            self.target = cands[0][1]
            self.reward_fn.reset(
                math.hypot(self.target[0] - self.x,
                           self.target[1] - self.y))
            self.navigator.current_path = []
            self.navigator.goal_pos     = None
        else:
            self._publish_cmd_vel(0.0, 0.0)

    # ─────────────────────────────────────────────────────────────────────────
    # SLAM
    # ─────────────────────────────────────────────────────────────────────────

    def _update_slam(self) -> int:
        if len(self.lidar_ranges) == 0:
            return 0
        new_cells  = 0
        now        = time.time()
        lidar_fov  = math.radians(360)
        lidar_ainc = (lidar_fov / len(self.lidar_ranges)
                      if len(self.lidar_ranges) > 0 else 0.01)

        for i, r in enumerate(self.lidar_ranges):
            if r >= self.lidar_max_range * 0.99:
                continue
            angle = self.yaw - lidar_fov / 2 + i * lidar_ainc
            ox = self.x + r * math.cos(angle)
            oy = self.y + r * math.sin(angle)
            gx, gy = self.grid.world_to_grid(ox, oy)
            self.grid.update_cell(gx, gy, True, now)
            steps = min(int(r / self.grid.resolution), 30)
            for s in range(1, steps + 1):
                t  = s / max(steps, 1)
                fx = self.x + t * r * math.cos(angle)
                fy = self.y + t * r * math.sin(angle)
                fgx, fgy = self.grid.world_to_grid(fx, fy)
                if self.grid.is_valid(fgx, fgy):
                    prev = self.grid.grid[fgx][fgy].visited
                    self.grid.update_cell(fgx, fgy, False, now)
                    if not prev:
                        new_cells += 1
        return new_cells

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLICATIONS
    # ─────────────────────────────────────────────────────────────────────────

    def _publish_cmd_vel(self, v_lin: float, v_ang: float):
        twist = Twist()
        twist.linear.x  = float(np.clip(v_lin,  -self.max_lin, self.max_lin))
        twist.angular.z = float(np.clip(v_ang,  -self.max_ang, self.max_ang))
        self.cmd_vel_pub.publish(twist)

    def _publish_occupancy_grid(self):
        msg = RosOccupancyGrid()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.info.resolution = self.grid.resolution
        msg.info.width      = self.grid.size
        msg.info.height     = self.grid.size
        msg.info.origin.position.x = (
            -self.grid.size / 2 * self.grid.resolution)
        msg.info.origin.position.y = (
            -self.grid.size / 2 * self.grid.resolution)
        data = []
        for j in range(self.grid.size):
            for i in range(self.grid.size):
                occ = self.grid.grid[i][j].occupancy
                if occ < 0.2:
                    data.append(0)
                elif occ > 0.6:
                    data.append(100)
                else:
                    data.append(-1)
        msg.data = data
        self.occ_pub.publish(msg)

    def _publish_path(self):
        if not self.navigator.current_path:
            return
        ma = MarkerArray()
        for i, (wx, wy) in enumerate(self.navigator.current_path):
            m = Marker()
            m.header.frame_id    = 'map'
            m.header.stamp       = self.get_clock().now().to_msg()
            m.ns   = 'path'; m.id   = i
            m.type = Marker.SPHERE; m.action = Marker.ADD
            m.pose.position.x = wx
            m.pose.position.y = wy
            m.pose.position.z = 0.05
            m.scale.x = m.scale.y = m.scale.z = 0.08
            m.color.a = 1.0
            m.color.r = 0.94; m.color.g = 0.55; m.color.b = 0.24
            ma.markers.append(m)

        line = Marker()
        line.header.frame_id = 'map'
        line.header.stamp    = self.get_clock().now().to_msg()
        line.ns = 'path_line'; line.id = 9999
        line.type   = Marker.LINE_STRIP; line.action = Marker.ADD
        line.scale.x = 0.03
        line.color.a = 0.8
        line.color.r = 0.94; line.color.g = 0.55; line.color.b = 0.24
        for wx, wy in self.navigator.current_path:
            p = Point(); p.x = wx; p.y = wy; p.z = 0.05
            line.points.append(p)
        ma.markers.append(line)
        self.path_pub.publish(ma)

    def _publish_status(self):
        s = self.mastery.get_stats()
        msg = String()
        msg.data = (
            f'updates={self.ppo.update_count} '
            f'steps={self.ppo.total_steps} '
            f'level={self.curriculum.cfg["name"]} '
            f'mastery={s["mastery"]*100:.1f}% '
            f'rl_conf={self.navigator.rl_confidence*100:.0f}%'
        )
        self.status_pub.publish(msg)

    # ─────────────────────────────────────────────────────────────────────────
    # PERSISTANCE
    # ─────────────────────────────────────────────────────────────────────────

    def _load_models(self):
        model_f = os.path.join(self.save_dir, 'rl_model.pkl')
        map_f   = os.path.join(self.save_dir, 'map.pkl')
        if os.path.exists(model_f):
            try:
                self.ppo.network.load(model_f)
                self.get_logger().info('🧠 Modèle RL chargé')
            except Exception as e:
                self.get_logger().warn(f'Modèle non chargé : {e}')
        if os.path.exists(map_f):
            try:
                with open(map_f, 'rb') as f:
                    g = pickle.load(f)
                if isinstance(g, LocalOccupancyGrid):
                    self.grid = g
                    self.get_logger().info('🗺️  Carte SLAM chargée')
            except Exception as e:
                self.get_logger().warn(f'Carte non chargée : {e}')

    def _save_models(self):
        model_f = os.path.join(self.save_dir, 'rl_model.pkl')
        map_f   = os.path.join(self.save_dir, 'map.pkl')
        try:
            self.ppo.network.save(model_f)
            tmp = map_f + '.tmp'
            with open(tmp, 'wb') as f:
                pickle.dump(self.grid, f)
            os.replace(tmp, map_f)
        except Exception as e:
            self.get_logger().warn(f'Sauvegarde échouée : {e}')


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main(args=None):
    rclpy.init(args=args)
    node = RLNavigationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._save_models()
        try:
            node._publish_cmd_vel(0.0, 0.0)
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
