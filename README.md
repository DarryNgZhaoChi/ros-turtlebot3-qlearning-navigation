# TurtleBot3 Q-Learning Autonomous Navigation

A ROS-based autonomous mobile robot navigation project developed as part of my MSc Robotics dissertation at the University of Sheffield.

## Project Overview

This project explores reinforcement learning for autonomous navigation in unknown environments using a TurtleBot3 mobile robot.

A Q-learning agent learns to navigate towards a target while avoiding obstacles using LiDAR-based environmental observations.

## Technologies

- ROS 1
- Gazebo
- Python
- Q-learning (Reinforcement Learning)
- TurtleBot3
- LiDAR

## Project Components

- **Qlearning.py** — Q-learning algorithm and learning logic.
- **Lidar.py** — LiDAR data processing.
- **Control.py** — Robot movement and control.
- **learning_node.py** — Main reinforcement learning node.
- **control_node.py** — Robot control node.
- **resume.py** — Training continuation functionality.
- **Plots.py** — Training result visualisation.

## Academic Context

**Programme:** MSc Robotics
**Institution:** University of Sheffield
**Dissertation:** Reinforcement Learning-Based Autonomous Navigation for Mobile Robots in Unknown Environments
**Period:** 2025

## Original Work and Attribution

This project builds upon the existing work by Aleksa Lukovic:

https://github.com/lukovicaleksa/autonomous-driving-turtlebot-with-reinforcement-learning

The original codebase has been modified and extended during my MSc research.

The original author and their contributions are acknowledged. This repository is currently private while permission and licensing considerations for redistribution of the inherited code are being clarified.

## Status

This repository is maintained as a private development and backup copy. Public redistribution is not currently authorised.
