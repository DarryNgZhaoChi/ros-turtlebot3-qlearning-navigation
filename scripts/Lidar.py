#!/usr/bin/env python
# Lidar.py
import numpy as np
from math import sqrt, degrees, pi, atan2
from std_msgs.msg import String
from sensor_msgs.msg import LaserScan








MAX_LIDAR_DISTANCE = 1.0
COLLISION_DISTANCE = 0.14
NEARBY_DISTANCE = 0.3
ZONE_0_LENGTH = 0.3
ZONE_1_LENGTH = 0.7
ANGLE_MAX = 360 - 1
ANGLE_MIN = 1 - 1
HORIZON_WIDTH = 75








def lidarScan(msgScan):
    distances = np.array([])
    angles = np.array([])
    for i in range(len(msgScan.ranges)):
        angle = degrees(i * msgScan.angle_increment)
        if msgScan.ranges[i] > MAX_LIDAR_DISTANCE:
            distance = MAX_LIDAR_DISTANCE
        elif msgScan.ranges[i] < msgScan.range_min:
            distance = msgScan.range_min
            if msgScan.ranges[i] < 0.01:
                distance = MAX_LIDAR_DISTANCE
        else:
            distance = msgScan.ranges[i]
        distances = np.append(distances, distance)
        angles = np.append(angles, angle)
    return (distances, angles)








def scanDiscretization(state_space, lidar, x, y, x_goal, y_goal, theta):
    x1 = 2  # Left zone (no obstacle)
    x2 = 2  # Right zone (no obstacle)
    x3 = 3  # Left sector (no obstacle)
    x4 = 3  # Right sector (no obstacle)
    x5 = 3  # Front sector (no obstacle)
    dist_to_goal = sqrt((x_goal - x)**2 + (y_goal - y)**2)
    dist_bin = (0 if dist_to_goal < 0.3 else
                1 if dist_to_goal < 0.6 else
                2 if dist_to_goal < 1.0 else
                3 if dist_to_goal < 1.5 else
                4)








    # Compute signed heading difference
    goal_angle = atan2(y_goal - y, x_goal - x)
    angle_diff = (goal_angle - theta + pi) % (2 * pi) - pi
    theta_diff_bin = (0 if abs(angle_diff) < pi/8 else
                     1 if pi/8 <= angle_diff < 3*pi/8 else
                     2 if 3*pi/8 <= angle_diff < 5*pi/8 else
                     3 if 5*pi/8 <= angle_diff <= pi else
                     4 if -pi/8 >= angle_diff > -3*pi/8 else
                     5 if -3*pi/8 >= angle_diff > -5*pi/8 else
                     6 if -5*pi/8 >= angle_diff >= -pi else
                     7)








    # Left zone
    lidar_left = min(lidar[ANGLE_MIN:(ANGLE_MIN + HORIZON_WIDTH)])
    if ZONE_1_LENGTH > lidar_left > ZONE_0_LENGTH:
        x1 = 1
    elif lidar_left <= ZONE_0_LENGTH:
        x1 = 0








    # Right zone
    lidar_right = min(lidar[(ANGLE_MAX - HORIZON_WIDTH):ANGLE_MAX])
    if ZONE_1_LENGTH > lidar_right > ZONE_0_LENGTH:
        x2 = 1
    elif lidar_right <= ZONE_0_LENGTH:
        x2 = 0


    # Sector definitions
    object_front = min(lidar[(ANGLE_MAX - HORIZON_WIDTH // 3):ANGLE_MAX]) < 1.0 or min(lidar[ANGLE_MIN:(ANGLE_MIN + HORIZON_WIDTH // 3)]) < 1.0
    object_left = min(lidar[ANGLE_MIN:(ANGLE_MIN + 2 * HORIZON_WIDTH // 3)]) < 1.0
    object_right = min(lidar[(ANGLE_MAX - 2 * HORIZON_WIDTH // 3):ANGLE_MAX]) < 1.0
    object_far_left = min(lidar[(ANGLE_MIN + HORIZON_WIDTH // 3):(ANGLE_MIN + HORIZON_WIDTH)]) < 1.0
    object_far_right = min(lidar[(ANGLE_MAX - HORIZON_WIDTH):(ANGLE_MAX - HORIZON_WIDTH // 3)]) < 1.0
    object_center = min(lidar[(ANGLE_MAX - HORIZON_WIDTH // 6):(ANGLE_MAX + HORIZON_WIDTH // 6)]) < 1.0


    # Left sector
    if object_front and object_left and not object_far_left:
        x3 = 0
    elif object_left and object_far_left and not object_front:
        x3 = 1
    elif object_front and object_left and object_far_left:
        x3 = 2


    # Right sector
    if object_front and object_right and not object_far_right:
        x4 = 0
    elif object_right and object_far_right and not object_front:
        x4 = 1
    elif object_front and object_right and object_far_right:
        x4 = 2


    # 🚀 Updated Front sector (x5): distance-based risk levels
    center_range =  lidar[180 - 15:180 + 15]
    min_front = np.min(center_range)


    if min_front < 0.2:
        x5 = 0  # Critical
    elif min_front < 0.4:
        x5 = 1  # Near
    elif min_front < 0.7:
        x5 = 2  # Far
    else:
        x5 = 3  # Clear


    state_ind = np.where(np.all(state_space == np.array([x1, x2, x3, x4, x5, dist_bin, theta_diff_bin]), axis=1))[0]
    return (int(state_ind[0]) if state_ind.size > 0 else 0, x1, x2, x3, x4, x5, dist_bin, theta_diff_bin)


def checkCrash(lidar):
    lidar_horizon = np.concatenate((lidar[(ANGLE_MIN + HORIZON_WIDTH):(ANGLE_MIN):-1], lidar[(ANGLE_MAX):(ANGLE_MAX - HORIZON_WIDTH):-1]))
    W = np.linspace(1.2, 1, len(lidar_horizon) // 2)
    W = np.append(W, np.linspace(1, 1.2, len(lidar_horizon) // 2))
    return np.min(W * lidar_horizon) < COLLISION_DISTANCE








def checkObjectNearby(lidar):
    lidar_horizon = np.concatenate((lidar[(ANGLE_MIN + HORIZON_WIDTH):(ANGLE_MIN):-1], lidar[(ANGLE_MAX):(ANGLE_MAX - HORIZON_WIDTH):-1]))
    W = np.linspace(1.4, 1, len(lidar_horizon) // 2)
    W = np.append(W, np.linspace(1, 1.4, len(lidar_horizon) // 2))
    return np.min(W * lidar_horizon) < NEARBY_DISTANCE








def checkGoalNear(x, y, x_goal, y_goal):
    ro = sqrt(pow((x_goal - x), 2) + pow((y_goal - y), 2))
    return ro < 0.2
