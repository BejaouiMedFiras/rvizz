#!/usr/bin/env python3
"""
🗺️  MAP VISUALIZER NODE — ROS2
Visualiseur live de la navigation RL dans un terminal (ASCII)
+ publier des marqueurs RViz2 supplémentaires.

Souscrit à :
  /rl_status       (std_msgs/String)  — stats RL
  /odom            (nav_msgs/Odometry) — position robot
  /scan            (sensor_msgs/LaserScan) — lidar
  /goal_pose       (geometry_msgs/PoseStamped) — cible courante

Publie :
  /viz_markers     (visualization_msgs/MarkerArray) — robot + cible + stats

Usage :
  ros2 run rl_navigation_ros2 map_visualizer   (si ajouté aux entry_points)
  python3 map_visualizer.py
"""

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import PoseStamped, Point
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String, ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


class MapVisualizerNode(Node):

    def __init__(self):
        super().__init__('map_visualizer')

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5)

        # ── Souscripteurs ────────────────────────────────────────────────────
        self.create_subscription(String,       '/rl_status', self._status_cb, 10)
        self.create_subscription(Odometry,     '/odom',      self._odom_cb,   sensor_qos)
        self.create_subscription(LaserScan,    '/scan',      self._scan_cb,   sensor_qos)
        self.create_subscription(PoseStamped,  '/goal_pose', self._goal_cb,   10)

        # ── Publieurs ────────────────────────────────────────────────────────
        self.marker_pub = self.create_publisher(MarkerArray, '/viz_markers', 10)

        # ── État ─────────────────────────────────────────────────────────────
        self.x     = 0.0; self.y    = 0.0; self.yaw = 0.0
        self.goal  = None
        self.scan  = None
        self.status_str = 'En attente…'

        # ── Timer affichage ──────────────────────────────────────────────────
        self.create_timer(1.0, self._display)
        self.create_timer(0.2, self._publish_markers)

        self.get_logger().info('🗺️  Map Visualizer démarré')

    # ─────────────────────────────────────────────────────────────────────────

    def _status_cb(self, msg: String):
        self.status_str = msg.data

    def _odom_cb(self, msg: Odometry):
        self.x   = msg.pose.pose.position.x
        self.y   = msg.pose.pose.position.y
        from tf_transformations import euler_from_quaternion
        q = msg.pose.pose.orientation
        _, _, self.yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])

    def _scan_cb(self, msg: LaserScan):
        self.scan = msg

    def _goal_cb(self, msg: PoseStamped):
        self.goal = (msg.pose.position.x, msg.pose.position.y)

    # ─────────────────────────────────────────────────────────────────────────

    def _display(self):
        """Affichage terminal ASCII."""
        goal_str = (f'({self.goal[0]:.2f}, {self.goal[1]:.2f})'
                    if self.goal else 'Aucune')
        dist_str = ''
        if self.goal:
            d = math.hypot(self.goal[0] - self.x, self.goal[1] - self.y)
            dist_str = f'  Dist: {d:.2f} m'

        print('\033[2J\033[H', end='')   # clear terminal
        print('╔══════════════════════════════════════════════════════╗')
        print('║        🤖 RL Navigation ROS2 — Visualiseur Live      ║')
        print('╠══════════════════════════════════════════════════════╣')
        print(f'║  Position : ({self.x:7.2f}, {self.y:7.2f})  '
              f'yaw={math.degrees(self.yaw):6.1f}°         ║')
        print(f'║  Cible    : {goal_str:<20s}{dist_str:<14s}║')
        print('╠══════════════════════════════════════════════════════╣')
        for part in self.status_str.split():
            print(f'║  {part:<50s}║')
        print('╠══════════════════════════════════════════════════════╣')
        if self.scan:
            n = len(self.scan.ranges)
            self._ascii_lidar(self.scan.ranges, n)
        print('╚══════════════════════════════════════════════════════╝')

    def _ascii_lidar(self, ranges, n, cols=52, rows=9):
        """Mini carte polaire ASCII du lidar."""
        grid = [['·'] * cols for _ in range(rows)]
        cx, cy = cols // 2, rows // 2
        grid[cy][cx] = 'R'   # robot au centre
        step = max(1, n // 72)
        for i in range(0, n, step):
            r = ranges[i]
            if math.isinf(r) or math.isnan(r) or r > self.scan.range_max:
                continue
            angle = self.scan.angle_min + i * self.scan.angle_increment
            norm  = r / self.scan.range_max
            px = int(cx + norm * (cols // 2 - 1) * math.cos(angle + math.pi / 2))
            py = int(cy - norm * (rows // 2 - 1) * math.sin(angle + math.pi / 2))
            if 0 <= px < cols and 0 <= py < rows:
                grid[py][px] = '█' if r < 1.0 else '░'
        # Cible
        if self.goal:
            dx = self.goal[0] - self.x; dy = self.goal[1] - self.y
            dist = math.hypot(dx, dy)
            angle = math.atan2(dy, dx) - self.yaw
            norm  = min(dist / 10.0, 1.0)
            px = int(cx + norm * (cols // 2 - 1) * math.cos(angle + math.pi / 2))
            py = int(cy - norm * (rows // 2 - 1) * math.sin(angle + math.pi / 2))
            if 0 <= px < cols and 0 <= py < rows:
                grid[py][px] = '★'
        for row in grid:
            print('║  ' + ''.join(row) + '  ║')

    # ─────────────────────────────────────────────────────────────────────────

    def _publish_markers(self):
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        # Robot arrow
        m = Marker()
        m.header.frame_id = 'odom'
        m.header.stamp    = stamp
        m.ns = 'robot'; m.id = 0
        m.type   = Marker.ARROW; m.action = Marker.ADD
        m.pose.position.x = self.x
        m.pose.position.y = self.y
        m.pose.position.z = 0.2
        import tf_transformations as tft
        q = tft.quaternion_from_euler(0, 0, self.yaw)
        m.pose.orientation.x = q[0]
        m.pose.orientation.y = q[1]
        m.pose.orientation.z = q[2]
        m.pose.orientation.w = q[3]
        m.scale.x = 0.5; m.scale.y = 0.08; m.scale.z = 0.08
        m.color = ColorRGBA(r=0.0, g=0.8, b=0.2, a=1.0)
        ma.markers.append(m)

        # Goal sphere
        if self.goal:
            g = Marker()
            g.header.frame_id = 'odom'
            g.header.stamp    = stamp
            g.ns = 'goal'; g.id = 1
            g.type   = Marker.SPHERE; g.action = Marker.ADD
            g.pose.position.x = self.goal[0]
            g.pose.position.y = self.goal[1]
            g.pose.position.z = 0.3
            g.pose.orientation.w = 1.0
            g.scale.x = g.scale.y = g.scale.z = 0.4
            g.color = ColorRGBA(r=1.0, g=0.2, b=0.2, a=0.9)
            ma.markers.append(g)

            # Goal text
            t = Marker()
            t.header.frame_id = 'odom'
            t.header.stamp    = stamp
            t.ns = 'goal_text'; t.id = 2
            t.type   = Marker.TEXT_VIEW_FACING; t.action = Marker.ADD
            t.pose.position.x = self.goal[0]
            t.pose.position.y = self.goal[1]
            t.pose.position.z = 0.7
            t.pose.orientation.w = 1.0
            t.scale.z = 0.25
            t.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            d = math.hypot(self.goal[0] - self.x, self.goal[1] - self.y)
            t.text = f'Goal ({d:.1f}m)'
            ma.markers.append(t)

        self.marker_pub.publish(ma)


def main(args=None):
    rclpy.init(args=args)
    node = MapVisualizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
