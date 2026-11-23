#!/usr/bin/env python
# Plotsper100.py
import os
import numpy as np
import matplotlib.pyplot as plt


# Path to log directory (same as in learning_node.py)
LOG_FILE_DIR = os.path.expanduser('~/catkin_ws/src/autonomous-driving-turtlebot-with-reinforcement-learning/Data/A_Training')


def load_data(filename):
   """Load data from a CSV file in LOG_FILE_DIR."""
   try:
       filepath = os.path.join(LOG_FILE_DIR, filename)
       if os.path.exists(filepath):
           return np.loadtxt(filepath, delimiter=',')
       else:
           print(f"File {filename} not found in {LOG_FILE_DIR}")
           return None
   except Exception as e:
       print(f"Error loading {filename}: {e}")
       return None


def average_per_n_episodes(data, n=100):
   """Compute the average of data per n episodes."""
   if data is None:
       return None
   num_episodes = len(data)
   num_blocks = num_episodes // n
   averaged_data = []
   for i in range(num_blocks):
       start_idx = i * n
       end_idx = (i + 1) * n
       block_data = data[start_idx:end_idx]
       if len(block_data) > 0:
           averaged_data.append(np.mean(block_data))
   return np.array(averaged_data)


def plot_training_data():
   # Load data from CSV files
   steps_per_episode = load_data('steps_per_episode.csv')
   reward_per_episode = load_data('reward_per_episode.csv')
   t_per_episode = load_data('t_per_episode(1).csv')
   reward_min_per_episode = load_data('reward_min_per_episode.csv')
   reward_max_per_episode = load_data('reward_max_per_episode.csv')
   reward_avg_per_episode = load_data('reward_avg_per_episode.csv')
   epsilon_per_episode = load_data('EPSILON_per_episode.csv')
   T_per_episode = load_data('T_per_episode.csv')


   # Check if required data is available
   if steps_per_episode is None or reward_per_episode is None:
       print("Required data files (steps_per_episode.csv, reward_per_episode.csv) are missing. Exiting.")
       return


   # Average data per 100 episodes
   avg_steps = average_per_n_episodes(steps_per_episode, n=100)
   avg_reward = average_per_n_episodes(reward_per_episode, n=100)
   avg_time = average_per_n_episodes(t_per_episode, n=100)
   avg_reward_min = average_per_n_episodes(reward_min_per_episode, n=100)
   avg_reward_max = average_per_n_episodes(reward_max_per_episode, n=100)
   avg_reward_avg = average_per_n_episodes(reward_avg_per_episode, n=100)
   avg_epsilon = average_per_n_episodes(epsilon_per_episode, n=100)
   avg_T = average_per_n_episodes(T_per_episode, n=100)


   # Generate x-axis for blocks (each block represents 100 episodes)
   num_blocks = len(avg_steps) if avg_steps is not None else 0
   blocks = np.arange(1, num_blocks + 1)


   # Plot 1: Average Steps per 100 Episodes
   if avg_steps is not None:
       plt.figure(figsize=(10, 6))
       plt.plot(blocks, avg_steps, label='Avg Steps per 100 Episodes', color='blue')
       plt.xlabel('Block of 100 Episodes')
       plt.ylabel('Average Steps')
       plt.title('Average Steps per 100 Episodes Over Training')
       plt.grid(True)
       plt.legend()
       plt.savefig(os.path.join(LOG_FILE_DIR, 'avg_steps_per_100_episodes.png'))
       plt.close()


   # Plot 2: Average Reward per 100 Episodes
   if avg_reward is not None:
       plt.figure(figsize=(10, 6))
       plt.plot(blocks, avg_reward, label='Avg Reward per 100 Episodes', color='green')
       plt.xlabel('Block of 100 Episodes')
       plt.ylabel('Average Total Reward')
       plt.title('Average Reward per 100 Episodes Over Training')
       plt.grid(True)
       plt.legend()
       plt.savefig(os.path.join(LOG_FILE_DIR, 'avg_reward_per_100_episodes.png'))
       plt.close()


   # Plot 3: Average Min/Max/Average Reward per 100 Episodes
   if avg_reward_min is not None and avg_reward_max is not None and avg_reward_avg is not None:
       plt.figure(figsize=(10, 6))
       plt.plot(blocks, avg_reward_max, label='Avg Max Reward', color='red', linestyle='--')
       plt.plot(blocks, avg_reward_avg, label='Avg Average Reward', color='purple')
       plt.plot(blocks, avg_reward_min, label='Avg Min Reward', color='orange', linestyle='--')
       plt.xlabel('Block of 100 Episodes')
       plt.ylabel('Average Reward')
       plt.title('Average Min/Max/Average Reward per 100 Episodes Over Training')
       plt.grid(True)
       plt.legend()
       plt.savefig(os.path.join(LOG_FILE_DIR, 'avg_reward_stats_per_100_episodes.png'))
       plt.close()


   # Plot 4: Average Episode Duration per 100 Episodes
   if avg_time is not None:
       plt.figure(figsize=(10, 6))
       plt.plot(blocks, avg_time, label='Avg Episode Duration', color='cyan')
       plt.xlabel('Block of 100 Episodes')
       plt.ylabel('Average Time (seconds)')
       plt.title('Average Episode Duration per 100 Episodes Over Training')
       plt.grid(True)
       plt.legend()
       plt.savefig(os.path.join(LOG_FILE_DIR, 'avg_t_per_100_episodes.png'))
       plt.close()


   # Plot 5: Average Exploration Parameter (Epsilon or T) per 100 Episodes
   if avg_epsilon is not None:
       plt.figure(figsize=(10, 6))
       plt.plot(blocks, avg_epsilon, label='Avg Epsilon', color='magenta')
       plt.xlabel('Block of 100 Episodes')
       plt.ylabel('Average Epsilon')
       plt.title('Average Epsilon per 100 Episodes Over Training')
       plt.grid(True)
       plt.legend()
       plt.savefig(os.path.join(LOG_FILE_DIR, 'avg_epsilon_per_100_episodes.png'))
       plt.close()
   elif avg_T is not None:
       plt.figure(figsize=(10, 6))
       plt.plot(blocks, avg_T, label='Avg Temperature (T)', color='magenta')
       plt.xlabel('Block of 100 Episodes')
       plt.ylabel('Average Temperature')
       plt.title('Average Temperature per 100 Episodes Over Training')
       plt.grid(True)
       plt.legend()
       plt.savefig(os.path.join(LOG_FILE_DIR, 'avg_T_per_100_episodes.png'))
       plt.close()


   print(f"Plots saved in {LOG_FILE_DIR}")


if __name__ == '__main__':
   plot_training_data()
