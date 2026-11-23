#!/usr/bin/env python
# Qlearning.py
import numpy as np
from math import sqrt, atan2, pi
from std_msgs.msg import String
from itertools import product
from sensor_msgs.msg import LaserScan
import random








STATE_SPACE_IND_MAX = 23039  # Updated for new state space (3x3x4x4x4x5x8)
STATE_SPACE_IND_MIN = 0
ACTIONS_IND_MAX = 2
ACTIONS_IND_MIN = 0








ANGLE_MAX = 360 - 1
ANGLE_MIN = 1 - 1
HORIZON_WIDTH = 75
T_MIN = 0.001
GOAL_THRESHOLD = 0.2








def createActions():
    actions = np.array([0, 1, 2])  # 0: forward, 1: left, 2: right
    return actions








def createStateSpace():
    x1 = set((0, 1, 2))  # Left zone
    x2 = set((0, 1, 2))  # Right zone
    x3 = set((0, 1, 2, 3))  # Left sector
    x4 = set((0, 1, 2, 3))  # Right sector
    x5 = set((0, 1, 2, 3))  # Front sector
    dist_bins = set((0, 1, 2, 3, 4))  # Distance to goal: <0.3m, 0.3-0.6m, 0.6-1.0m, 1.0-1.5m, >1.5m
    theta_diff_bins = set((0, 1, 2, 3, 4, 5, 6, 7))  # Heading difference: [-180°, 180°]
    state_space = set(product(x1, x2, x3, x4, x5, dist_bins, theta_diff_bins))
    return np.array(list(state_space))








def createQTable(n_states, n_actions):
    Q_table = np.zeros((n_states, n_actions))
    return Q_table








def readQTable(path):
    Q_table = np.genfromtxt(path, delimiter=' , ')
    return Q_table








def saveQTable(path, Q_table):
    np.savetxt(path, Q_table, delimiter=' , ')








def getBestAction(Q_table, state_ind, actions):
    if STATE_SPACE_IND_MIN <= state_ind <= STATE_SPACE_IND_MAX:
        status = 'getBestAction => OK'
        a_ind = np.argmax(Q_table[state_ind, :])
        a = actions[a_ind]
    else:
        status = 'getBestAction => INVALID STATE INDEX'
        a = getRandomAction(actions)
    return (a, status)








def getRandomAction(actions):
    a_ind = np.random.randint(len(actions))
    return actions[a_ind]








def epsiloGreedyExploration(Q_table, state_ind, actions, epsilon):
    if np.random.uniform() > epsilon and STATE_SPACE_IND_MIN <= state_ind <= STATE_SPACE_IND_MAX:
        status = 'epsiloGreedyExploration => OK'
        (a, status_gba) = getBestAction(Q_table, state_ind, actions)
        if status_gba == 'getBestAction => INVALID STATE INDEX':
            status = 'epsiloGreedyExploration => INVALID STATE INDEX'
    else:
        status = 'epsiloGreedyExploration => OK'
        a = getRandomAction(actions)
    return (a, status)








def softMaxSelection(Q_table, state_ind, actions, T):
    if STATE_SPACE_IND_MIN <= state_ind <= STATE_SPACE_IND_MAX:
        status = 'softMaxSelection => OK'
        n_actions = len(actions)
        P = np.exp(Q_table[state_ind, :] / T) / np.sum(np.exp(Q_table[state_ind, :] / T))
        if T < T_MIN or np.any(np.isnan(P)):
            (a, status_gba) = getBestAction(Q_table, state_ind, actions)
            if status_gba == 'getBestAction => INVALID STATE INDEX':
                status = 'softMaxSelection => INVALID STATE INDEX'
        else:
            rnd = np.random.uniform()
            status = 'softMaxSelection => OK'
            if P[0] > rnd:
                a = 0
            elif P[0] <= rnd and (P[0] + P[1]) > rnd:
                a = 1
            elif (P[0] + P[1]) <= rnd:
                a = 2
            else:
                status = 'softMaxSelection => Boltzmann distribution error => getBestAction '
                status += f'\r\nP = ({P[0]}, {P[1]}, {P[2]}), rnd = {rnd}'
                status += f'\r\nQ({state_ind},:) = ({Q_table[state_ind, 0]}, {Q_table[state_ind, 1]}, {Q_table[state_ind, 2]})'
                (a, status_gba) = getBestAction(Q_table, state_ind, actions)
                if status_gba == 'getBestAction => INVALID STATE INDEX':
                    status = 'softMaxSelection => INVALID STATE INDEX'
    else:
        status = 'softMaxSelection => INVALID STATE INDEX'
        a = getRandomAction(actions)
    return (a, status)








def getReward(action, prev_action, lidar, prev_lidar, crash, x, y, prev_x, prev_y, x_goal, y_goal, theta, episode, ep_steps, log_file):
    dist = sqrt((x - x_goal) ** 2 + (y - y_goal) ** 2)
    prev_dist = sqrt((prev_x - x_goal) ** 2 + (prev_y - y_goal) ** 2)
    min_scan = min([x for x in lidar if x > 0]) if len([x for x in lidar if x > 0]) > 0 else 0.3
    goal_reached = dist < GOAL_THRESHOLD
    goal_angle = atan2(y_goal - y, x_goal - x)
    angle_diff = (goal_angle - theta + pi) % (2 * pi) - pi  # Signed angle difference
    theta_diff_bin = (0 if abs(angle_diff) < pi/8 else
                     1 if pi/8 <= angle_diff < 3*pi/8 else
                     2 if 3*pi/8 <= angle_diff < 5*pi/8 else
                     3 if 5*pi/8 <= angle_diff <= pi else
                     4 if -pi/8 >= angle_diff > -3*pi/8 else
                     5 if -3*pi/8 >= angle_diff > -5*pi/8 else
                     6 if -5*pi/8 >= angle_diff >= -pi else
                     7)


    if crash:
        return -150, True
    elif goal_reached:
        return 500, True
    elif ep_steps >= 500:
        return -100, True
    else:
        # Distance reward
        if prev_dist != float('inf'):
            if prev_dist - dist >= 0:
                distance_reward = min(10.0 * (prev_dist - dist) + 1.0 / (dist + 0.1), 2.0)
            else:
                distance_reward = max(90.0 * (prev_dist - dist), -60.0)
        else:
            distance_reward = 0.0


        # Heading reward (based on absolute angle for consistency)
        heading_reward = (pi - abs(angle_diff)) * 0.5


        # Obstacle penalty
        obstacle_penalty = -7.0 * (0.3 - min_scan) / 0.3 if min_scan < 0.3 else 0.0


        # Time penalty
        time_penalty = -1.0


        # Orientation penalty (scaled by bin, rewarding correct turn direction)
        orientation_penalty = -4.0 * (abs(angle_diff) / pi) * (theta_diff_bin / 7.0) if abs(angle_diff) > pi/16 else 0.0
        if (theta_diff_bin in [1, 2, 3] and action == 2) or (theta_diff_bin in [4, 5, 6] and action == 1):
            orientation_penalty *= 0.5  # Reduce penalty if action aligns with turn direction


        reward = distance_reward + heading_reward + obstacle_penalty + time_penalty + orientation_penalty


        # Log reward components
        from learning_node import SHOW_REWARD_COMPONENTS
        if SHOW_REWARD_COMPONENTS:
            reward_text = (
                f'\r\nReward Components (Step {ep_steps}, Episode {episode}):\r\n'
                f'Distance Reward: {distance_reward:.2f}\r\n'
                f'Heading Reward: {heading_reward:.2f}\r\n'
                f'Obstacle Penalty: {obstacle_penalty:.2f}\r\n'
                f'Time Penalty: {time_penalty:.2f}\r\n'
                f'Orientation Penalty: {orientation_penalty:.2f}\r\n'
                f'Total Reward: {reward:.2f}\r\n'
            )
            print(reward_text)
            log_file.write(reward_text)








        return reward, False








def updateQTable(Q_table, state_ind, action, reward, next_state_ind, alpha, gamma):
    if STATE_SPACE_IND_MIN <= state_ind <= STATE_SPACE_IND_MAX and STATE_SPACE_IND_MIN <= next_state_ind <= STATE_SPACE_IND_MAX:
        status = 'updateQTable => OK'
        Q_table[state_ind, action] = (1 - alpha) * Q_table[state_ind, action] + alpha * (reward + gamma * max(Q_table[next_state_ind, :]))
    else:
        status = 'updateQTable => INVALID STATE INDEX'
    return (Q_table, status)








def store_transition(replay_buffer, state, action, reward, next_state, terminal):
    replay_buffer.append((state, action, reward, next_state, terminal))








def updateQTableWithReplay(Q_table, replay_buffer, batch_size=32, alpha=0.5, gamma=0.9):
    if len(replay_buffer) < batch_size:
        return Q_table, 'updateQTableWithReplay => INSUFFICIENT DATA'
    batch = random.sample(replay_buffer, batch_size)
    for state, action, reward, next_state, terminal in batch:
        target = reward if terminal else reward + gamma * np.max(Q_table[next_state, :])
        Q_table[state, action] = (1 - alpha) * Q_table[state, action] + alpha * target
    return Q_table, 'updateQTableWithReplay => OK'
