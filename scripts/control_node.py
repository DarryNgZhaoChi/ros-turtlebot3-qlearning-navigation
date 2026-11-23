#!/usr/bin/env python
import rospy
from time import time
from datetime import datetime
import numpy as np
import os
from gazebo_msgs.srv import SpawnModel, DeleteModel
from geometry_msgs.msg import Pose
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from gazebo_msgs.msg import ModelState


# Paths for data and modules
DATA_PATH = os.path.expanduser('~/catkin_ws/src/autonomous-driving-turtlebot-with-reinforcement-learning/Data')
MODULES_PATH = os.path.expanduser('~/catkin_ws/src/autonomous-driving-turtlebot-with-reinforcement-learning/scripts')
import sys
sys.path.insert(0, MODULES_PATH)


from Qlearning import *
from Lidar import *
from Control import *


# Episode parameters
MAX_EPISODES = 100
MAX_STEPS_PER_EPISODE = 500
MIN_TIME_BETWEEN_ACTIONS = 0.1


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


RANDOM_GOAL_POS = True


# Log file directory
LOG_FILE_DIR = os.path.join(DATA_PATH, 'Log_validation_DarryUltimate25000')
Q_TABLE_PATH = os.path.join(DATA_PATH, 'Log_learning_DarryUltimate', 'Qtable.csv')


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


def initValidation():
    global actions, state_space, Q_table
    actions = createActions()
    state_space = createStateSpace()
    Q_table = readQTable(Q_TABLE_PATH)
    if Q_table is None:
        rospy.logerr("Failed to load Q-table. Terminating.")
        rospy.signal_shutdown("Q-table load failure")
    print('Loaded Q-table shape:', Q_table.shape)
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


def spawnGoalMarker(x, y):
    global spawn_model_client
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


def initParams():
    global ep_steps, ep_reward, episode, steps_per_episode, reward_per_episode
    global crash, t_ep, t_per_episode, t_sim_start, t_step
    global log_sim_info, log_sim_params
    global now_start, now_stop
    global robot_in_pos, first_action_taken
    global prev_x, prev_y, X_GOAL, Y_GOAL
    global spawn_model_client, delete_model_client
    global stagnation_counter
    global prev_lidar, prev_action, prev_state_ind
    global success_count, crash_count
    success_count = 0
    crash_count = 0


    os.makedirs(LOG_FILE_DIR, exist_ok=True)
    log_sim_info = open(os.path.join(LOG_FILE_DIR, 'LogInfo.txt'), 'w+')
    log_sim_params = open(os.path.join(LOG_FILE_DIR, 'LogParams.txt'), 'w+')


    rospy.wait_for_service('/gazebo/spawn_sdf_model')
    rospy.wait_for_service('/gazebo/delete_model')
    spawn_model_client = rospy.ServiceProxy('/gazebo/spawn_sdf_model', SpawnModel)
    delete_model_client = rospy.ServiceProxy('/gazebo/delete_model', DeleteModel)


    ep_steps = 0
    ep_reward = 0
    episode = 1
    crash = 0
    stagnation_counter = 0
    steps_per_episode = np.array([])
    reward_per_episode = np.array([])
    t_per_episode = np.array([])


    robot_in_pos = False
    first_action_taken = False
    prev_x = X_INIT
    prev_y = Y_INIT
    prev_lidar = None
    prev_action = None
    prev_state_ind = None
    if RANDOM_GOAL_POS and episode <= 1:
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


    text = '\r\n' + 'VALIDATION START ==> ' + dt_string_start + '\r\n\r\n'
    print(text)
    log_sim_info.write(text)
    log_sim_params.write(text)


    text = '\r\nValidation parameters: \r\n'
    text += '--------------------------------------- \r\n'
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
    text += 'STATE_SPACE_SIZE = %d \r\n' % (STATE_SPACE_IND_MAX + 1)
    log_sim_params.write(text)


if __name__ == '__main__':
    try:
        rospy.init_node('validation_node', anonymous=False)
        rate = rospy.Rate(10)


        setPosPub = rospy.Publisher('/gazebo/set_model_state', ModelState, queue_size=10)
        velPub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)


        initValidation()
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
                    text += 'MAX EPISODES REACHED(%d), VALIDATION FINISHED ==> ' % MAX_EPISODES + dt_string_stop + '\r\n'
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
                    rospy.signal_shutdown('End of validation')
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


                        t_ep = rospy.Time.now()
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
                        if RANDOM_GOAL_POS:
                            text += 'GOAL POSITION = ( %.2f , %.2f ) \r\n' % (X_GOAL, Y_GOAL)
                        print(text)
                        log_sim_info.write('\r\n'+text)


                        steps_per_episode = np.append(steps_per_episode, ep_steps)
                        reward_per_episode = np.append(reward_per_episode, ep_reward)
                        t_per_episode = np.append(t_per_episode, ep_time)


                        np.savetxt(os.path.join(LOG_FILE_DIR, 'steps_per_episode.csv'), steps_per_episode, delimiter=' , ')
                        np.savetxt(os.path.join(LOG_FILE_DIR, 'reward_per_episode.csv'), reward_per_episode, delimiter=' , ')
                        np.savetxt(os.path.join(LOG_FILE_DIR, 't_per_episode.csv'), t_per_episode, delimiter=' , ')
                        with open(os.path.join(LOG_FILE_DIR, 'episode_rewards.txt'), 'a') as f:
                            f.write(f'{ep_steps},{ep_reward}\n')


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
                        if RANDOM_GOAL_POS and episode <= 1:
                            X_GOAL, Y_GOAL = 0.5, 0.5
                            spawnGoalMarker(X_GOAL, Y_GOAL)
                        elif RANDOM_GOAL_POS:
                            X_GOAL, Y_GOAL = selectRandomGoal()
                            spawnGoalMarker(X_GOAL, Y_GOAL)
                        else:
                            X_GOAL = 2.0
                            Y_GOAL = -1.0
                            spawnGoalMarker(X_GOAL, Y_GOAL)
                        episode += 1
                    else:
                        ep_steps += 1
                        if not robot_in_pos:
                            robotStop(velPub)
                            ep_steps -= 1
                            first_action_taken = False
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
                            action = np.argmax(Q_table[state_ind])  # Greedy action selection
                            status_rda = robotDoAction(velPub, action)
                            prev_lidar = lidar
                            prev_action = action
                            prev_state_ind = state_ind
                            first_action_taken = True
                            if not status_rda == 'robotDoAction => OK':
                                print('\r\n', status_rda, '\r\n')
                                log_sim_info.write('\r\n'+status_rda+'\r\n')
                        else:
                            (lidar, angles) = lidarScan(msgScan)
                            (state_ind, x1, x2, x3, x4, x5, dist_bin, theta_diff_bin) = scanDiscretization(state_space, lidar, x, y, X_GOAL, Y_GOAL, getRotation(odomMsg))
                            crash = checkCrash(lidar)
                            reward, terminal_state = getReward(action, prev_action, lidar, prev_lidar, crash, x, y, prev_x, prev_y, X_GOAL, Y_GOAL, getRotation(odomMsg), episode, ep_steps, log_sim_info)
                            action = np.argmax(Q_table[state_ind])  # Greedy action selection
                            status_rda = robotDoAction(velPub, action)
                            if not status_rda == 'robotDoAction => OK':
                                print('\r\n', status_rda, '\r\n')
                                log_sim_info.write('\r\n'+status_rda+'\r\n')
                            ep_reward += reward
                            prev_lidar = lidar
                            prev_action = action
                            prev_state_ind = state_ind
                            prev_x = x
                            prev_y = y
    except rospy.ROSInterruptException:
        robotStop(velPub)
        deleteGoalMarker()
        print('Validation terminated!')
        log_sim_info.close()
        log_sim_params.close()
        pass
