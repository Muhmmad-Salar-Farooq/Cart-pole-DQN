# DQN on CartPole-v1

A compact, reproducible implementation of Deep Q-Networks (DQN) that solves CartPole-v1 using Stable-Baselines3 and Gymnasium. Built to run end to end on a free Google Colab instance.

## Overview

This project trains a DQN agent to balance a pole on a moving cart. The agent learns purely from interaction, with no prior knowledge of the physics. The pipeline covers the full RL workflow: environment setup, training, evaluation, visualization, and model persistence.

## Highlights

- Trains to near-maximum reward (500) in minutes on a free Colab CPU or GPU
- Learning curve with moving-average smoothing
- Deterministic evaluation over 20 episodes
- Recorded video of the trained agent
- Model saved to and loaded from Google Drive
- Hyperparameter comparison experiment (baseline vs. tuned agent)

## Tech Stack

| Component | Tool |
|---|---|
| Algorithm | DQN (Mnih et al., 2015) |
| RL Library | Stable-Baselines3 |
| Environment | Gymnasium (CartPole-v1) |
| Visualization | Matplotlib, MoviePy |
| Runtime | Google Colab |

## Method

DQN approximates the action-value function with a neural network and stabilizes training using two key ideas from the original paper:

- **Experience replay:** transitions are stored in a buffer and sampled randomly, which breaks correlation between consecutive samples.
- **Target network:** a periodically updated copy of the Q-network provides stable learning targets.

Exploration follows an epsilon-greedy schedule, decaying from 1.0 to 0.05.

## Hyperparameters

| Parameter | Baseline | Tuned |
|---|---|---|
| Learning rate | 1e-3 | 5e-4 |
| Network | [64, 64] | [128, 128] |
| Batch size | 64 | 128 |
| Buffer size | 50,000 | 50,000 |
| Gamma | 0.99 | 0.99 |
| Target update interval | 250 | 250 |
| Training steps | 50,000 | 100,000 |

## Getting Started

1. Open the notebook in Google Colab.
2. Install dependencies:
   ```bash
   pip install stable-baselines3 gymnasium[classic-control] moviepy
   ```
3. Run all cells in order.

## Roadmap

- [ ] LunarLander-v3
- [ ] Atari Pong with CNN-based DQN
- [ ] Double DQN and Dueling DQN comparison

## License

MIT
