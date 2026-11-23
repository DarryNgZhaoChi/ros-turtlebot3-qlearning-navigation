#!/usr/bin/env python
# learning_node.py (Ultimate_Original with Resume Capability)
import rospy
from time import time
from time import sleep
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import random
from gazebo_msgs.srv import SpawnModel, DeleteModel
from geometry_msgs.msg import Pose
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from gazebo_msgs.msg import ModelState
from collections import deque
import random
import os
import pickle


# Resolve project paths relative to this script
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULES_PATH = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(PROJECT_DIR, 'Data')

sys.path.insert(0, MODULES_PATH)


from Qlearning import *
from Lidar import *
from Control import *


# Episode parameters
MAX_EPISODES = 25000
MAX_STEPS_PER_EPISODE = 500
MIN_TIME_BETWEEN_ACTIONS = 0.1


# Learning parameters
ALPHA = 0.1
GAMMA = 0.999
T_INIT = 25
T_GRAD = 0.995
T_MIN = 0.01
EPSILON_INIT = 0.9
EPSILON_GRAD = 0.9995
EPSILON_MIN = 0.1
EXPLORATION_FUNCTION = 2


# Initial position
X_INIT = -0.5
Y_INIT = -2.0
THETA_INIT = 90.0


# Goal position boundaries
X_GOAL_MIN = -1.8
X_GOAL_MAX = 1.8
Y_GOAL_MIN = -1.8
Y_GOAL_MAX = 1.8


# Obstacle positions
OBSTACLES = [
    (-1.0, 1.0), (0.0, 1.0), (1.0, 1.0),
    (-1.0, 0.0), (0.0, 0.0), (1.0, 0.0),
    (-1.0, -1.0), (0.0, -1.0), (1.0, -1.0)
]


RANDOM_INIT_POS = True
RANDOM_GOAL_POS = True


# Log file directory
LOG_FILE_DIR = os.path.join(DATA_PATH, 'Log_learning_DarryUltimate')
Q_SOURCE_DIR = LOG_FILE_DIR  # Set to load saved Q-table from previous training


# Reward logging switch
SHOW_REWARD_COMPONENTS = True


# SDF model for the goal marker
GOAL_MARKER_SDF = """<?xml version="1.0" ?>
<sdf version="1.7">
  <model name="goal_marker">
    <static>true</static>
    <link name="goal_link">
      <visual name="goal_visual">
        <geometry>
          <sphere>
            <radius>0.1</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0 1 0 1</ambient>
          <diffuse>0 1 0 1</diffuse>
        </material>
      </visual>
      <pose>0 0 0.1 0 0 0</pose>
    </link>
  </model>
</sdf>"""


def initLearning():
    global actions, state_space, Q_table, replay_buffer
    actions = createActions()
    state_space = createStateSpace()
    if Q_SOURCE_DIR != '':
        Q_table = readQTable(os.path.join(Q_SOURCE_DIR, 'Qtable.csv'))
        # Load replay buffer if it exists
        replay_buffer_path = os.path.join(Q_SOURCE_DIR, 'replay_buffer.pkl')
        if os.path.exists(replay_buffer_path):
            with open(replay_buffer_path, 'rb') as f:
                replay_buffer = pickle.load(f)
        else:
            replay_buffer = deque(maxlen=10000)
    else:
        Q_table = createQTable(len(state_space), len(actions))
        replay_buffer = deque(maxlen=10000)
    print('Initial Q-table shape:', Q_table.shape)
    print('State space size:', len(state_space))


def isObstacleFree(x, y):
    tolerance = 0.3
    for ox, oy in OBSTACLES:
        distance = np.sqrt((x - ox)**2 + (y - oy)**2)
        if distance < tolerance:
            return False
    return True


def selectRandomGoal():
    max_attempts = 100
    for attempt in range(max_attempts):
        x_goal = np.random.uniform(X_GOAL_MIN, X_GOAL_MAX)
        y_goal = np.random.uniform(Y_GOAL_MIN, Y_GOAL_MAX)
        init_distance = np.sqrt((x_goal - X_INIT)**2 + (y_goal - Y_INIT)**2)
        if isObstacleFree(x_goal, y_goal) and init_distance > 0.5:
            print(f"Selected goal at ({x_goal:.2f}, {y_goal:.2f}) after {attempt+1} attempts")
            return x_goal, y_goal
    print("Warning: Could not find obstacle-free goal after max attempts. Using default.")
    return 0.5, 0.5


def initParams():
    global T, EPSILON, alpha, gamma
    global ep_steps, ep_reward, episode, steps_per_episode, reward_per_episode, T_per_episode, EPSILON_per_episode
    global ep_reward_arr, reward_max_per_episode, reward_min_per_episode, reward_avg_per_episode
    global crash, t_ep, t_per_episode, t_sim_start, t_step
    global log_sim_info, log_sim_params
    global now_start, now_stop
    global robot_in_pos, first_action_taken
    global prev_x, prev_y, X_GOAL, Y_GOAL
    global spawn_model_client, delete_model_client
    global stagnation_counter
    global prev_lidar, prev_action, prev_state_ind
    global success_count, crash_count


    os.makedirs(LOG_FILE_DIR, exist_ok=True)
    log_sim_info = open(os.path.join(LOG_FILE_DIR, 'LogInfo.txt'), 'a+')  # Append mode to preserve existing logs
    log_sim_params = open(os.path.join(LOG_FILE_DIR, 'LogParams.txt'), 'a+')


    rospy.wait_for_service('/gazebo/spawn_sdf_model')
    rospy.wait_for_service('/gazebo/delete_model')
    spawn_model_client = rospy.ServiceProxy('/gazebo/spawn_sdf_model', SpawnModel)
    delete_model_client = rospy.ServiceProxy('/gazebo/delete_model', DeleteModel)


    # Initialize or load parameters
    if Q_SOURCE_DIR != '' and os.path.exists(os.path.join(Q_SOURCE_DIR, 'steps_per_episode.csv')):
        # Load saved state variables
        steps_per_episode = np.loadtxt(os.path.join(Q_SOURCE_DIR, 'steps_per_episode.csv'), delimiter=',')
        episode = len(steps_per_episode) + 1
        reward_per_episode = np.loadtxt(os.path.join(Q_SOURCE_DIR, 'reward_per_episode.csv'), delimiter=',')
        T_per_episode = np.loadtxt(os.path.join(Q_SOURCE_DIR, 'T_per_episode.csv'), delimiter=',')
        EPSILON_per_episode = np.loadtxt(os.path.join(Q_SOURCE_DIR, 'EPSILON_per_episode.csv'), delimiter=',')
        reward_min_per_episode = np.loadtxt(os.path.join(Q_SOURCE_DIR, 'reward_min_per_episode.csv'), delimiter=',')
        reward_max_per_episode = np.loadtxt(os.path.join(Q_SOURCE_DIR, 'reward_max_per_episode.csv'), delimiter=',')
        reward_avg_per_episode = np.loadtxt(os.path.join(Q_SOURCE_DIR, 'reward_avg_per_episode.csv'), delimiter=',')
        t_per_episode = np.loadtxt(os.path.join(Q_SOURCE_DIR, 't_per_episode.csv'), delimiter=',')
        T = T_per_episode[-1] if T_per_episode.size > 0 else T_INIT
        EPSILON = EPSILON_per_episode[-1] if EPSILON_per_episode.size > 0 else EPSILON_INIT
        # Calculate success_count and crash_count from logs if needed
        success_count = 0
        crash_count = 0
        log_info_path = os.path.join(Q_SOURCE_DIR, 'LogInfo.txt')
        if os.path.exists(log_info_path):
            with open(log_info_path, 'r') as f:
                for line in f:
                    if 'GOAL REACHED' in line:
                        success_count += 1
                    elif 'CRASH' in line:
                        crash_count += 1
        else:
            print("LogInfo.txt not found. Historical success/crash counts start at zero.")
    else:
        # Initialize new training
        T = T_INIT
        EPSILON = EPSILON_INIT
        episode = 1
        steps_per_episode = np.array([])
        reward_per_episode = np.array([])
        T_per_episode = np.array([])
        EPSILON_per_episode = np.array([])
        reward_min_per_episode = np.array([])
        reward_max_per_episode = np.array([])
        reward_avg_per_episode = np.array([])
        t_per_episode = np.array([])
        success_count = 0
        crash_count = 0


    alpha = ALPHA
    gamma = GAMMA


    ep_steps = 0
    ep_reward = 0
    crash = 0
    stagnation_counter = 0
    ep_reward_arr = np.array([])


    robot_in_pos = False
    first_action_taken = False
    prev_x = X_INIT
    prev_y = Y_INIT
    prev_lidar = None
    prev_action = None
    prev_state_ind = None
    if RANDOM_GOAL_POS and episode <= 500:
        X_GOAL, Y_GOAL = 0.5, 0.5
        spawnGoalMarker(X_GOAL, Y_GOAL)
    elif RANDOM_GOAL_POS:
        X_GOAL, Y_GOAL = selectRandomGoal()
        spawnGoalMarker(X_GOAL, Y_GOAL)
    else:
        X_GOAL = 2.0
        Y_GOAL = -1.0
        spawnGoalMarker(X_GOAL, Y_GOAL)


    t_0 = rospy.Time.now()
    t_start = rospy.Time.now()
    while not (t_start > t_0):
        t_start = rospy.Time.now()
    t_ep = t_start
    t_sim_start = t_start
    t_step = t_start


    now_start = datetime.now()
    dt_string_start = now_start.strftime("%d/%m/%Y %H:%M:%S")


    text = '\r\n' + 'SIMULATION START ==> ' + dt_string_start + '\r\n\r\n'
    print(text)
    log_sim_info.write(text)
    log_sim_params.write(text)


    text = '\r\nSimulation parameters: \r\n'
    text += '--------------------------------------- \r\n'
    if RANDOM_INIT_POS:
        text += 'INITIAL POSITION = RANDOM \r\n'
    else:
        text += 'INITIAL POSITION = ( %.2f , %.2f , %.2f ) \r\n' % (X_INIT, Y_INIT, THETA_INIT)
    if RANDOM_GOAL_POS:
        text += 'GOAL POSITION = RANDOM within x: [%.1f, %.1f], y: [%.1f, %.1f], excluding obstacles (min distance 0.3 m): %s \r\n' % (X_GOAL_MIN, X_GOAL_MAX, Y_GOAL_MIN, Y_GOAL_MAX, str(OBSTACLES))
    else:
        text += 'GOAL POSITION = ( %.2f , %.2f ) \r\n' % (X_GOAL, Y_GOAL)
    text += '--------------------------------------- \r\n'
    text += 'MAX_EPISODES = %d \r\n' % MAX_EPISODES
    text += 'MAX_STEPS_PER_EPISODE = %d \r\n' % MAX_STEPS_PER_EPISODE
    text += 'MIN_TIME_BETWEEN_ACTIONS = %.2f s \r\n' % MIN_TIME_BETWEEN_ACTIONS
    text += '--------------------------------------- \r\n'
    text += 'ALPHA = %.2f \r\n' % ALPHA
    text += 'GAMMA = %.2f \r\n' % GAMMA
    if EXPLORATION_FUNCTION == 1:
        text += 'T_INIT = %.3f \r\n' % T_INIT
        text += 'T_GRAD = %.3f \r\n' % T_GRAD
        text += 'T_MIN = %.3f \r\n' % T_MIN
    else:
        text += 'EPSILON_INIT = %.3f \r\n' % EPSILON_INIT
        text += 'EPSILON_GRAD = %.3f \r\n' % EPSILON_GRAD
        text += 'EPSILON_MIN = %.3f \r\n' % EPSILON_MIN
    text += '--------------------------------------- \r\n'
    text += 'MAX_LIDAR_DISTANCE = %.2f \r\n' % MAX_LIDAR_DISTANCE
    text += 'COLLISION_DISTANCE = %.2f \r\n' % COLLISION_DISTANCE
    text += 'ZONE_0_LENGTH = %.2f \r\n' % ZONE_0_LENGTH
    text += 'ZONE_1_LENGTH = %.2f \r\n' % ZONE_1_LENGTH
    text += '--------------------------------------- \r\n'
    text += 'CONST_LINEAR_SPEED_FORWARD = %.3f \r\n' % CONST_LINEAR_SPEED_FORWARD
    text += 'CONST_ANGULAR_SPEED_FORWARD = %.3f \r\n' % CONST_ANGULAR_SPEED_FORWARD
    text += 'CONST_LINEAR_SPEED_TURN = %.3f \r\n' % CONST_LINEAR_SPEED_TURN
    text += 'CONST_ANGULAR_SPEED_TURN = %.3f \r\n' % CONST_ANGULAR_SPEED_TURN
    text += 'SHOW_REWARD_COMPONENTS = %s \r\n' % str(SHOW_REWARD_COMPONENTS)
    text += 'STATE_SPACE_SIZE = %d \r\n' % (STATE_SPACE_IND_MAX + 1)
    log_sim_params.write(text)


def spawnGoalMarker(x, y):
    global spawn_model_client, GOAL_MARKER_SDF
    try:
        pose = Pose()
        pose.position.x = x
        pose.position.y = y
        pose.position.z = 0.1
        spawn_model_client('goal_marker', GOAL_MARKER_SDF, '', pose, 'world')
        print(f'Spawned goal marker at ({x:.2f}, {y:.2f})')
    except rospy.ServiceException as e:
        print(f'Failed to spawn goal marker: {e}')


def deleteGoalMarker():
    global delete_model_client
    try:
        delete_model_client('goal_marker')
        print('Deleted goal marker')
    except rospy.ServiceException as e:
        print(f'Failed to delete goal marker: {e}')


if __name__ == '__main__':
    try:
        global actions, state_space, Q_table, replay_buffer
        global T, EPSILON, alpha, gamma
        global ep_steps, ep_reward, episode, steps_per_episode, reward_per_episode, T_per_episode, EPSILON_per_episode
        global ep_reward_arr, reward_max_per_episode, reward_min_per_episode, reward_avg_per_episode
        global crash, t_ep, t_per_episode, t_sim_start, t_step
        global log_sim_info, log_sim_params
        global now_start, now_stop
        global robot_in_pos, first_action_taken
        global prev_x, prev_y, X_GOAL, Y_GOAL
        global spawn_model_client, delete_model_client
        global stagnation_counter
        global prev_lidar, prev_action, prev_state_ind


        rospy.init_node('learning_node', anonymous=False)
        rate = rospy.Rate(10)


        setPosPub = rospy.Publisher('/gazebo/set_model_state', ModelState, queue_size=10)
        velPub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)


        initLearning()
        initParams()


        while not rospy.is_shutdown():
            msgScan = rospy.wait_for_message('/scan', LaserScan)
            odomMsg = rospy.wait_for_message('/odom', Odometry)


            step_time = (rospy.Time.now() - t_step).to_sec()
            if step_time > MIN_TIME_BETWEEN_ACTIONS:
                t_step = rospy.Time.now()
                if step_time > 2:
                    text = '\r\nTOO BIG STEP TIME: %.2f s' % step_time
                    print(text)
                    log_sim_info.write(text+'\r\n')


                if episode > MAX_EPISODES:
                    sim_time = (rospy.Time.now() - t_sim_start).to_sec()
                    sim_time_h = sim_time // 3600
                    sim_time_m = (sim_time - sim_time_h * 3600) // 60
                    sim_time_s = sim_time - sim_time_h * 3600 - sim_time_m * 60
                    now_stop = datetime.now()
                    dt_string_stop = now_stop.strftime("%d/%m/%Y %H:%M:%S")
                    real_time_delta = (now_stop - now_start).total_seconds()
                    real_time_h = real_time_delta // 3600
                    real_time_m = (real_time_delta - real_time_h * 3600) // 60
                    real_time_s = real_time_delta - real_time_h * 3600 - real_time_m * 60


                    text = '--------------------------------------- \r\n\r\n'
                    text += 'MAX EPISODES REACHED(%d), LEARNING FINISHED ==> ' % MAX_EPISODES + dt_string_stop + '\r\n'
                    text += 'Simulation time: %d:%d:%d  h/m/s \r\n' % (sim_time_h, sim_time_m, sim_time_s)
                    text += 'Real time: %d:%d:%d  h/m/s \r\n' % (real_time_h, real_time_m, real_time_s)
                    text += 'Success rate: %.2f%% (%d/%d episodes)\r\n' % (success_count / episode * 100, success_count, episode)
                    text += 'Crash rate: %.2f%% (%d/%d episodes)\r\n' % (crash_count / episode * 100, crash_count, episode)


                    print(text)
                    log_sim_info.write('\r\n'+text+'\r\n')
                    log_sim_params.write(text+'\r\n')


                    deleteGoalMarker()
                    log_sim_info.close()
                    log_sim_params.close()
                    rospy.signal_shutdown('End of learning')
                else:
                    ep_time = (rospy.Time.now() - t_ep).to_sec()
                    (x, y) = getPosition(odomMsg)
                    theta = getRotation(odomMsg)
                    if not robot_in_pos:
                        distance_to_goal = ((x - X_GOAL) ** 2 + (y - Y_GOAL) ** 2) ** 0.5
                        print(f'Initial position: ({x:.2f}, {y:.2f}), Goal: ({X_GOAL:.2f}, {Y_GOAL:.2f}), Distance: {distance_to_goal:.2f}')
                    goal_near = checkGoalNear(x, y, X_GOAL, Y_GOAL)
                    if abs(x - prev_x) < 0.01 and abs(y - prev_y) < 0.01:
                        stagnation_counter += 1
                        if stagnation_counter > 50:
                            crash = True
                    else:
                        stagnation_counter = 0


                    if (crash or ep_steps >= MAX_STEPS_PER_EPISODE or (goal_near and ep_steps > 0)) and robot_in_pos:
                        robotStop(velPub)
                        deleteGoalMarker()
                        (lidar, angles) = lidarScan(rospy.wait_for_message('/scan', LaserScan))
                        odomMsg = rospy.wait_for_message('/odom', Odometry)
                        (x, y) = getPosition(odomMsg)
                        theta = getRotation(odomMsg)
                        if crash:
                            (x_crash, y_crash) = (x, y)
                            theta_crash = degrees(theta)
                            reward, terminal = getReward(prev_action, prev_action, lidar, prev_lidar, crash, x_crash, y_crash, prev_x, prev_y, X_GOAL, Y_GOAL, theta, episode, ep_steps, log_sim_info)
                        elif goal_near:
                            reward, terminal = getReward(prev_action, prev_action, lidar, prev_lidar, crash, x, y, prev_x, prev_y, X_GOAL, Y_GOAL, theta, episode, ep_steps, log_sim_info)
                            ep_reward += reward
                        else:
                            reward = -100
                            terminal = True
                        if prev_state_ind is not None and prev_action is not None and prev_lidar is not None:
                            store_transition(replay_buffer, prev_state_ind, prev_action, reward, state_ind, terminal)
                            (Q_table, status_uqt) = updateQTable(Q_table, prev_state_ind, prev_action, reward, state_ind, alpha, gamma)
                            if not status_uqt == 'updateQTable => OK':
                                print('\r\n', status_uqt, '\r\n')
                                log_sim_info.write('\r\n'+status_uqt+'\r\n')
                        t_ep = rospy.Time.now()
                        reward_min = np.min(ep_reward_arr) if ep_reward_arr.size > 0 else 0
                        reward_max = np.max(ep_reward_arr) if ep_reward_arr.size > 0 else 0
                        reward_avg = np.mean(ep_reward_arr) if ep_reward_arr.size > 0 else 0
                        now = datetime.now()
                        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")


                        text = '---------------------------------------\r\n'
                        if crash:
                            crash_count += 1
                            text += '\r\nEpisode %d ==> CRASH {%.2f,%.2f,%.2f}    ' % (episode, x_crash, y_crash, theta_crash) + dt_string
                        elif ep_steps >= MAX_STEPS_PER_EPISODE:
                            text += '\r\nEpisode %d ==> MAX STEPS PER EPISODE REACHED {%d}    ' % (episode, MAX_STEPS_PER_EPISODE) + dt_string
                        elif goal_near:
                            success_count += 1
                            text += '\r\nEpisode %d ==> GOAL REACHED {%.2f,%.2f}    ' % (episode, x, y) + dt_string
                        else:
                            text += '\r\nEpisode %d ==> UNKNOWN TERMINAL CASE    ' % episode + dt_string
                        text += '\r\nepisode time: %.2f s (avg step: %.2f s) \r\n' % (ep_time, ep_time / ep_steps if ep_steps > 0 else 0)
                        text += 'episode steps: %d \r\n' % ep_steps
                        text += 'episode reward: %.2f \r\n' % ep_reward
                        text += 'episode max | avg | min reward: %.2f | %.2f | %.2f \r\n' % (reward_max, reward_avg, reward_min)
                        if EXPLORATION_FUNCTION == 1:
                            text += 'T = %f \r\n' % T
                        else:
                            text += 'EPSILON = %f \r\n' % EPSILON
                        if RANDOM_GOAL_POS:
                            text += 'GOAL POSITION = ( %.2f , %.2f ) \r\n' % (X_GOAL, Y_GOAL)
                        print(text)
                        log_sim_info.write('\r\n'+text)


                        steps_per_episode = np.append(steps_per_episode, ep_steps)
                        reward_per_episode = np.append(reward_per_episode, ep_reward)
                        T_per_episode = np.append(T_per_episode, T)
                        EPSILON_per_episode = np.append(EPSILON_per_episode, EPSILON)
                        t_per_episode = np.append(t_per_episode, ep_time)
                        reward_min_per_episode = np.append(reward_min_per_episode, reward_min)
                        reward_max_per_episode = np.append(reward_max_per_episode, reward_max)
                        reward_avg_per_episode = np.append(reward_avg_per_episode, reward_avg)


                        # Save data
                        saveQTable(os.path.join(LOG_FILE_DIR, 'Qtable.csv'), Q_table)
                        np.savetxt(os.path.join(LOG_FILE_DIR, 'StateSpace.csv'), state_space, '%d')
                        np.savetxt(os.path.join(LOG_FILE_DIR, 'steps_per_episode.csv'), steps_per_episode, delimiter=',')
                        np.savetxt(os.path.join(LOG_FILE_DIR, 'reward_per_episode.csv'), reward_per_episode, delimiter=',')
                        np.savetxt(os.path.join(LOG_FILE_DIR, 'T_per_episode.csv'), T_per_episode, delimiter=',')
                        np.savetxt(os.path.join(LOG_FILE_DIR, 'EPSILON_per_episode.csv'), EPSILON_per_episode, delimiter=',')
                        np.savetxt(os.path.join(LOG_FILE_DIR, 'reward_min_per_episode.csv'), reward_min_per_episode, delimiter=',')
                        np.savetxt(os.path.join(LOG_FILE_DIR, 'reward_max_per_episode.csv'), reward_max_per_episode, delimiter=',')
                        np.savetxt(os.path.join(LOG_FILE_DIR, 'reward_avg_per_episode.csv'), reward_avg_per_episode, delimiter=',')
                        np.savetxt(os.path.join(LOG_FILE_DIR, 't_per_episode.csv'), t_per_episode, delimiter=',')
                        with open(os.path.join(LOG_FILE_DIR, 'episode_rewards.txt'), 'a') as f:
                            f.write(f'{ep_steps},{ep_reward}\n')
                        # Save replay buffer
                        with open(os.path.join(LOG_FILE_DIR, 'replay_buffer.pkl'), 'wb') as f:
                            pickle.dump(replay_buffer, f)


                        ep_reward_arr = np.array([])
                        ep_steps = 0
                        ep_reward = 0
                        crash = 0
                        stagnation_counter = 0
                        robot_in_pos = False
                        first_action_taken = False
                        prev_x = X_INIT
                        prev_y = Y_INIT
                        prev_lidar = None
                        prev_action = None
                        prev_state_ind = None
                        if RANDOM_GOAL_POS and episode <= 500:
                            X_GOAL, Y_GOAL = 0.5, 0.5
                            spawnGoalMarker(X_GOAL, Y_GOAL)
                        elif RANDOM_GOAL_POS:
                            X_GOAL, Y_GOAL = selectRandomGoal()
                            spawnGoalMarker(X_GOAL, Y_GOAL)
                        else:
                            X_GOAL = 2.0
                            Y_GOAL = -1.0
                            spawnGoalMarker(X_GOAL, Y_GOAL)
                        if T > T_MIN:
                            T = T_GRAD * T
                        if EPSILON > EPSILON_MIN:
                            EPSILON = EPSILON_GRAD * EPSILON
                        episode = episode + 1
                    else:
                        ep_steps = ep_steps + 1
                        if not robot_in_pos:
                            robotStop(velPub)
                            ep_steps = ep_steps - 1
                            first_action_taken = False
                            if RANDOM_INIT_POS:
                                (x_init, y_init, theta_init) = robotSetRandomPos(setPosPub)
                            else:
                                (x_init, y_init, theta_init) = robotSetPos(setPosPub, X_INIT, Y_INIT, THETA_INIT)
                            odomMsg = rospy.wait_for_message('/odom', Odometry)
                            (x, y) = getPosition(odomMsg)
                            theta = degrees(getRotation(odomMsg))
                            distance_to_goal = ((x - X_GOAL) ** 2 + (y - Y_GOAL) ** 2) ** 0.5
                            print(f'Set position: ({x:.2f}, {y:.2f}), Distance to goal: {distance_to_goal:.2f}')
                            if abs(x - x_init) < 0.01 and abs(y - y_init) < 0.01 and abs(theta - theta_init) < 1:
                                robot_in_pos = True
                                prev_x = x
                                prev_y = y
                        elif not first_action_taken:
                            (lidar, angles) = lidarScan(msgScan)
                            (state_ind, x1, x2, x3, x4, x5, dist_bin, theta_diff_bin) = scanDiscretization(state_space, lidar, x, y, X_GOAL, Y_GOAL, getRotation(odomMsg))
                            crash = checkCrash(lidar)
                            if EXPLORATION_FUNCTION == 1:
                                (action, status_strat) = softMaxSelection(Q_table, state_ind, actions, T)
                            else:
                                (action, status_strat) = epsiloGreedyExploration(Q_table, state_ind, actions, T)
                            status_rda = robotDoAction(velPub, action)
                            prev_lidar = lidar
                            prev_action = action
                            prev_state_ind = state_ind
                            first_action_taken = True
                            if not (status_strat == 'softMaxSelection => OK' or status_strat == 'epsiloGreedyExploration => OK'):
                                print('\r\n', status_strat, '\r\n')
                                log_sim_info.write('\r\n'+status_strat+'\r\n')
                            if not status_rda == 'robotDoAction => OK':
                                print('\r\n', status_rda, '\r\n')
                                log_sim_info.write('\r\n'+status_rda+'\r\n')
                        else:
                            (lidar, angles) = lidarScan(msgScan)
                            (state_ind, x1, x2, x3, x4, x5, dist_bin, theta_diff_bin) = scanDiscretization(state_space, lidar, x, y, X_GOAL, Y_GOAL, getRotation(odomMsg))
                            crash = checkCrash(lidar)
                            (reward, terminal_state) = getReward(action, prev_action, lidar, prev_lidar, crash, x, y, prev_x, prev_y, X_GOAL, Y_GOAL, getRotation(odomMsg), episode, ep_steps, log_sim_info)
                            if prev_state_ind is None or prev_action is None or prev_lidar is None:
                                text = '\r\nSkipping store_transition: undefined variables - prev_state_ind: %s, prev_action: %s, prev_lidar: %s\r\n' % (prev_state_ind, prev_action, prev_lidar)
                                print(text)
                                log_sim_info.write(text)
                            else:
                                store_transition(replay_buffer, prev_state_ind, prev_action, reward, state_ind, terminal_state or crash or (goal_near and ep_steps > 0))
                            (Q_table, status_uqt) = updateQTable(Q_table, prev_state_ind, prev_action, reward, state_ind, alpha, gamma)
                            if ep_steps % 10 == 0 and len(replay_buffer) >= 32:
                                print(f'Replay buffer size: {len(replay_buffer)}')
                                (Q_table, status_replay) = updateQTableWithReplay(Q_table, replay_buffer, batch_size=32, alpha=alpha, gamma=gamma)
                                if status_replay != 'updateQTableWithReplay => OK':
                                    print('\r\n', status_replay, '\r\n')
                                    log_sim_info.write('\r\n'+status_replay+'\r\n')
                            if EXPLORATION_FUNCTION == 1:
                                (action, status_strat) = softMaxSelection(Q_table, state_ind, actions, T)
                            else:
                                (action, status_strat) = epsiloGreedyExploration(Q_table, state_ind, actions, T)
                            status_rda = robotDoAction(velPub, action)
                            if not status_uqt == 'updateQTable => OK':
                                print('\r\n', status_uqt, '\r\n')
                                log_sim_info.write('\r\n'+status_uqt+'\r\n')
                            if not (status_strat == 'softMaxSelection => OK' or status_strat == 'epsiloGreedyExploration => OK'):
                                print('\r\n', status_strat, '\r\n')
                                log_sim_info.write('\r\n'+status_strat+'\r\n')
                            if not status_rda == 'robotDoAction => OK':
                                print('\r\n', status_rda, '\r\n')
                                log_sim_info.write('\r\n'+status_rda+'\r\n')
                            ep_reward = ep_reward + reward
                            ep_reward_arr = np.append(ep_reward_arr, reward)
                            prev_lidar = lidar
                            prev_action = action
                            prev_state_ind = state_ind
                            prev_x = x
                            prev_y = y


    except rospy.ROSInterruptException:
        robotStop(velPub)
        deleteGoalMarker()
        print('Simulation terminated!')
        log_sim_info.close()
        log_sim_params.close()
        pass
