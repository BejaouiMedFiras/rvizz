# RL Navigation ROS2 🤖

**Deep Reinforcement Learning Navigation — PPO (100 % NumPy) — ROS2 Jazzy + Gazebo Harmonic + RViz2**

Conversion complète du contrôleur Webots `mobile_robot_controller.py` vers un package ROS2 professionnel, simulable avec Gazebo Harmonic et visualisable dans RViz2.

---

## Architecture

```
rl_navigation_ros2/
├── rl_navigation_ros2/          # Package Python
│   ├── robot_node.py            # Nœud ROS2 principal
│   ├── map_visualizer.py        # Visualiseur terminal + marqueurs RViz
│   ├── rl_agent.py              # PPO Actor-Critic (NumPy uniquement)
│   ├── grid_map.py              # Grille SLAM locale
│   ├── astar.py                 # Planificateur A*
│   ├── hybrid_navigator.py      # Navigateur RL + A*
│   ├── state_extractor.py       # Extraction état 42D
│   ├── reward.py                # Reward shaping
│   ├── curriculum.py            # Curriculum learning
│   ├── map_mastery.py           # Suivi de maîtrise de carte
│   ├── normalization.py         # Normalisation en ligne
│   └── utils.py                 # analyze_obstacles()
├── launch/
│   ├── simulation.launch.py     # Simulation complète (Gazebo + RViz + RL)
│   ├── spawn_robot.launch.py    # Spawn robot seul
│   └── rl_only.launch.py        # Nœud RL seul (vrai robot)
├── urdf/
│   └── mobile_robot.urdf.xacro  # Robot 4 roues (diff drive)
├── worlds/
│   └── navigation_world.sdf     # Arène 20×20m avec obstacles
├── config/
│   ├── rl_params.yaml           # Paramètres ROS2
│   └── rviz/navigation.rviz     # Configuration RViz2
└── package.xml / setup.py
```

---

## Prérequis

| Dépendance | Version |
|---|---|
| Ubuntu | 24.04 LTS |
| ROS2 | Jazzy Jalisco |
| Gazebo | Harmonic (gz-sim 8) |
| Python | 3.12 |
| NumPy | ≥ 1.24 |

```bash
# Dépendances ROS2
sudo apt install \
  ros-jazzy-ros-gz-sim \
  ros-jazzy-ros-gz-bridge \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-xacro \
  ros-jazzy-tf2-ros \
  ros-jazzy-tf2-geometry-msgs \
  ros-jazzy-tf-transformations \
  python3-numpy

# tf_transformations (si absent)
pip3 install transforms3d --break-system-packages
```

---

## Installation

```bash
# 1 — Copier dans votre workspace
cp -r rl_navigation_ros2 ~/ros2_ws/src/

# 2 — Build
cd ~/ros2_ws
colcon build --packages-select rl_navigation_ros2 --symlink-install

# 3 — Source
source install/setup.bash
```

---

## Lancement

### Simulation complète (recommandé)
```bash
ros2 launch rl_navigation_ros2 simulation.launch.py
```

### Sans GUI Gazebo (serveur headless)
```bash
ros2 launch rl_navigation_ros2 simulation.launch.py headless:=true
```

### Sans RViz
```bash
ros2 launch rl_navigation_ros2 simulation.launch.py rviz:=false
```

### Nœud RL uniquement (Gazebo déjà lancé)
```bash
ros2 launch rl_navigation_ros2 rl_only.launch.py
```

### Visualiseur terminal
```bash
ros2 run rl_navigation_ros2 map_visualizer
```

---

## Envoyer une cible

### Via RViz2
Dans RViz2 → outil **"2D Nav Goal"** (clic sur la carte).

### Via terminal
```bash
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
  '{header: {frame_id: "map"}, pose: {position: {x: 5.0, y: 3.0, z: 0.0},
   orientation: {w: 1.0}}}'
```

---

## Topics ROS2

| Topic | Type | Rôle |
|---|---|---|
| `/scan` | `sensor_msgs/LaserScan` | Entrée lidar |
| `/odom` | `nav_msgs/Odometry` | Odométrie robot |
| `/goal_pose` | `geometry_msgs/PoseStamped` | Cible de navigation |
| `/cmd_vel` | `geometry_msgs/Twist` | Commande vitesse |
| `/rl_map` | `nav_msgs/OccupancyGrid` | Carte SLAM locale |
| `/path_markers` | `visualization_msgs/MarkerArray` | Chemin A* |
| `/rl_status` | `std_msgs/String` | Stats RL (updates, niveau, etc.) |
| `/viz_markers` | `visualization_msgs/MarkerArray` | Robot + cible (visualiseur) |

---

## Persistance

Le modèle et la carte sont sauvegardés automatiquement toutes les 500 steps dans `~/.ros/rl_nav/` :

```
~/.ros/rl_nav/
├── rl_model.pkl   # Poids du réseau PPO
└── map.pkl        # Carte SLAM locale
```

Pour réinitialiser :
```bash
rm -rf ~/.ros/rl_nav/
```

---

## Architecture RL

```
LaserScan (360 rays) ──► StateExtractor ──► vecteur 42D
Odometry              ──► (36 secteurs lidar + dist + sin/cos + v_lin + v_ang + free_ratio)
                               │
                               ▼
                     RunningNormalization
                               │
                               ▼
                         PPO Network
                    Input(42) → Shared(256,256)
                      ├─► Actor(64) → tanh → (v_lin_raw, v_ang_raw)
                      └─► Critic(64) → Value
                               │
                               ▼
                     HybridNavigator
                      ├─ RL pur  (conf ≥ 0.6, voie libre)
                      └─ A* path following (sinon)
                               │
                               ▼
                        cmd_vel (Twist)
```

---

## Curriculum Learning

| Niveau | Nom | Distance cible | Pénalité obs. |
|---|---|---|---|
| 0 | Débutant | 1–3 m | ×1.0 |
| 1 | Élève | 2–6 m | ×1.5 |
| 2 | Avancé | 4–12 m | ×2.0 |
| 3 | Expert | 6–25 m | ×3.0 |

Promotion après **5 succès** consécutifs, rétrogradation après **8 échecs**.

---

## Différences Webots → ROS2

| Webots | ROS2 |
|---|---|
| `robot.step(timestep)` | Timer 50 Hz (`create_timer`) |
| `gps.getValues()` | `/odom` topic |
| `imu.getRollPitchYaw()` | `/odom` + `tf_transformations` |
| `lidar.getRangeImage()` | `/scan` topic |
| `motor.setVelocity()` | `/cmd_vel` Twist |
| `HybridNavigator` retourne `(ol, or_)` | retourne `(v_lin, v_ang)` |
| Fichier `command.txt` | `/goal_pose` topic |
| `OccupancyGrid` (locale) | `LocalOccupancyGrid` (évite conflit `nav_msgs`) |
