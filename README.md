# TurtleBot3 Q-Learning Autonomous Navigation

A ROS-based autonomous mobile robot navigation project developed as part of my MSc Robotics dissertation at the University of Sheffield.

## Project Overview

This project investigates tabular reinforcement learning for autonomous mobile robot navigation in unknown environments using a TurtleBot3 Burger in ROS and Gazebo.

A Q-learning agent learns a navigation policy through interaction with its environment. It uses LiDAR measurements to observe nearby obstacles, determines its current state, and selects movement actions to reach a target while avoiding collisions.

The objective is to develop an autonomous navigation strategy without relying on a pre-built map or a predefined path.

The link to the Demo of the project can be found here : https://www.youtube.com/watch?v=Yq0gb6p8PYk&t=4s

## System Architecture

The navigation system consists of the following main components:

1. **Environmental Perception:** LiDAR measurements provide information about nearby obstacles.
2. **State Representation:** Sensor observations are processed and discretised into states for the Q-learning agent.
3. **Reinforcement Learning:** A Q-table stores estimated action values, which are updated through interaction with the environment and reward feedback.
4. **Robot Control:** Selected actions are translated into velocity commands to control the TurtleBot3.
5. **Performance Evaluation:** Training and validation data are recorded for analysing navigation performance.

### ROS Interfaces

| Interface | Purpose |
|---|---|
| `/scan` | LiDAR measurements |
| `/odom` | Robot odometry |
| `/cmd_vel` | Robot velocity commands |
| `/gazebo/set_model_state` | Gazebo model positioning |
| `/gazebo/spawn_sdf_model` | Spawn the goal marker |
| `/gazebo/delete_model` | Remove the goal marker |

## Technologies

- ROS 1 (Noetic)
- Gazebo Classic
- Python 3
- NumPy
- Matplotlib
- Q-learning (Reinforcement Learning)
- TurtleBot3 Burger
- LiDAR

## Project Structure

```text
ros-turtlebot3-qlearning-navigation/
├── scripts/
│   ├── Qlearning.py
│   ├── Lidar.py
│   ├── Control.py
│   ├── learning_node.py
│   ├── control_node.py
│   ├── resume.py
│   └── Plots.py
├── Data/                  # Local training and validation data
├── CMakeLists.txt
├── package.xml
├── .gitignore
└── README.md
```

### Main Components

- **Qlearning.py** — Q-learning algorithm, state space and action-value functions.
- **Lidar.py** — LiDAR data processing and state representation.
- **Control.py** — Robot movement and control functions.
- **learning_node.py** — Main reinforcement learning node for training.
- **control_node.py** — Validation node for evaluating a trained Q-table.
- **resume.py** — Training continuation using previously saved learning data.
- **Plots.py** — Training result visualisation.

## Installation

### Prerequisites

The project requires:

- ROS 1 Noetic
- Gazebo Classic
- TurtleBot3 ROS packages
- Python 3
- NumPy and Matplotlib

### 1. Create a Catkin workspace

```bash
mkdir -p ~/catkin_ws/src
cd ~/catkin_ws/src
```

### 2. Obtain the repository

Clone this private repository into the workspace's `src` directory using your GitHub access:

```bash
git clone https://github.com/DarryNgZhaoChi/ros-turtlebot3-qlearning-navigation.git
```

### 3. Install ROS dependencies

```bash
cd ~/catkin_ws
source /opt/ros/noetic/setup.bash
rosdep install --from-paths src --ignore-src -r -y
```

### 4. Build the workspace

```bash
catkin_make
source devel/setup.bash
```

### 5. Configure the TurtleBot3 model

```bash
export TURTLEBOT3_MODEL=burger
```

The model setting should be configured in each terminal used to run the simulation or project nodes.

## Running the Project

The following instructions describe the intended execution sequence. A complete Gazebo training and validation run should still be tested in the target environment before treating these instructions as runtime-verified.

### 1. Start the Gazebo simulation

In the first terminal:

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash
export TURTLEBOT3_MODEL=burger

roslaunch turtlebot3_gazebo turtlebot3_world.launch
```

This launches the standard TurtleBot3 Gazebo world with the Burger model.

### 2. Start Q-learning training

In a second terminal:

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash
export TURTLEBOT3_MODEL=burger

rosrun turtlebot3_qlearning_navigation learning_node.py
```

The training node initialises a new Q-table and learns through interaction with the simulated environment.

Current script settings:

- Maximum episodes: 20,000
- Maximum steps per episode: 500
- Learning rate (alpha): 0.1
- Discount factor (gamma): 0.999

**Important:** The training node opens its existing training log files in write mode. Back up existing training data before starting a new training run.

### 3. Run validation

After training, the saved Q-table can be evaluated using:

```bash
rosrun turtlebot3_qlearning_navigation control_node.py
```

The validation node loads:

```text
Data/Log_learning_DarryUltimate/Qtable.csv
```

Current validation settings:

- Maximum episodes: 100
- Maximum steps per episode: 500

The validation node writes results to:

```text
Data/Log_validation_DarryUltimate25000/
```

**Important:** Back up existing validation logs before running validation again, as the log files are opened in write mode.

### 4. Resume training

To continue training using previously saved learning data:

```bash
rosrun turtlebot3_qlearning_navigation resume.py
```

The resume node attempts to restore:

- Previously trained Q-table
- Replay buffer, if available
- Episode number and training history
- Reward statistics
- Exploration and temperature parameters

The required training files are expected under:

```text
Data/Log_learning_DarryUltimate/
```

The replay buffer and historical `LogInfo.txt` are optional in the current implementation. However, the training-history CSV files are required when restoring an existing training session.

## Training Data

Training and validation data are stored locally in the `Data/` directory.

Typical training outputs include:

- `Qtable.csv`
- `StateSpace.csv`
- `replay_buffer.pkl`
- `steps_per_episode.csv`
- `reward_per_episode.csv`
- `EPSILON_per_episode.csv`
- `reward_min_per_episode.csv`
- `reward_max_per_episode.csv`
- `reward_avg_per_episode.csv`
- `T_per_episode.csv`
- `t_per_episode.csv`
- `LogInfo.txt`
- `LogParams.txt`

The local `Data/` directory is excluded from Git through `.gitignore`. Therefore, a fresh repository clone does not include the trained Q-table or historical experiment results. Preserve and back up these files separately if you intend to reproduce or resume the experiments.

## Academic Context

**Programme:** MSc Robotics  
**Institution:** University of Sheffield  
**Dissertation:** Reinforcement Learning-Based Autonomous Navigation for Mobile Robots in Unknown Environments  
**Period:** 2025

## Original Work and Attribution

This project builds upon the existing work by Aleksa Lukovic:

https://github.com/lukovicaleksa/autonomous-driving-turtlebot-with-reinforcement-learning

The original codebase has been modified and extended during my MSc research.

<!-- The original author and their contributions are acknowledged. This repository is currently private while permission and licensing considerations for redistribution of the inherited code are being clarified. -->

<!--
## Project Status

This repository is maintained as a private development and backup copy.

Public redistribution is not currently authorised. No independent licence is granted by this repository.
-->
