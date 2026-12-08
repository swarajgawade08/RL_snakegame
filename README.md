Autonomous Snake Game Using Deep Reinforcement Learning

Abstract

This project presents an autonomous agent that learns to play the classic Snake game through Deep Q-Learning (DQN), a model-free reinforcement learning technique. The agent perceives the game state through eleven hand-engineered boolean features describing local danger, current heading, and food position, and selects actions using a feedforward neural network trained via the Bellman optimality equation. The implementation uses PyTorch for the learning component and Pygame for the simulation environment, with a separate human-playable build provided for baseline comparison. Over successive episodes, the agent's policy converges toward food-seeking, collision-avoiding behavior without any explicit programming of game strategy.

Index Terms — Reinforcement Learning, Deep Q-Network (DQN), Snake Game, PyTorch, Pygame, Experience Replay, Epsilon-Greedy Policy

---

I. Introduction

Reinforcement learning (RL) addresses the problem of sequential decision-making, where an agent learns an optimal policy through interaction with an environment and a scalar reward signal. The Snake game serves as a compact yet non-trivial testbed for RL: the agent must balance immediate reward-seeking (consuming food) against long-horizon risk avoidance (not trapping itself with its own growing body).

This project implements the agent using Deep Q-Learning, in which a neural network approximates the action-value function Q(s, a) rather than maintaining an explicit table, allowing generalization across the large state space produced by the snake's growing length and changing food position.

II. Related Work

The architecture follows the standard Deep Q-Network formulation introduced by Mnih et al. (2015), adapted here with a low-dimensional, feature-engineered state representation rather than raw pixel input, which substantially reduces network size and training time while preserving the core exploration-exploitation and experience-replay mechanisms of the original DQN approach.

III. System Architecture

A. Game Environment

The environment (`game.py`) is implemented in Pygame on a 640×480 grid composed of 20-pixel blocks. At each step, the agent supplies a relative action — *straight*, *turn right*, or *turn left* — which the environment maps onto an absolute direction. The environment returns:

- Reward: +10 for consuming food, −10 for collision or exceeding a frame-based timeout (`100 × len(snake)`), 0 otherwise.
- Game-over flag: triggered by boundary collision or self-collision.
- Score: the running count of food items consumed.

A manually controllable variant (`snake_game_human.py`) using arrow-key input is included as a non-learning baseline and a sanity check on game mechanics.

B. State Representation

The state vector (`Agent.get_state`) consists of 11 binary features:

1. Danger straight ahead, danger to the right, danger to the left (3 features)
2. Current movement direction — left, right, up, down (4 features, one-hot)
3. Food position relative to the snake's head — left, right, up, down (4 features)

This compact encoding allows the network to learn a generalizable local policy rather than memorizing absolute board positions.

C. Neural Network Architecture

The Q-function is approximated by a fully connected feedforward network (`model.py`):

```
Input layer:   11 neurons  (state vector)
Hidden layer: 256 neurons, ReLU activation
Output layer:   3 neurons  (Q-values for straight, right, left)
```

The action with the highest predicted Q-value is selected during exploitation.

D. Training Algorithm

Training follows the Deep Q-Learning update rule:

```
Q_target(s,a) = r                                  if episode terminates
Q_target(s,a) = r + γ · max_a' Q(s', a')            otherwise
```

where γ = 0.9 is the discount factor. The network is optimized by minimizing the mean-squared error between predicted and target Q-values using the Adam optimizer (learning rate = 0.001).

Two training modes are used in combination:

- hort-term memory: a single-step update performed immediately after every action.
- Long-term memory (experience replay): a batch of up to 1,000 transitions sampled uniformly at random from a replay buffer of capacity 100,000, used to decorrelate sequential training samples.

Exploration is governed by an epsilon-greedy schedule, ε = 80 − n_games, causing the agent to explore more in early episodes and exploit its learned policy increasingly as training progresses.

 IV. Implementation

 A. Technology Stack

| Component         | Technology       |
|--------------------|------------------|
| Game environment   | Pygame           |
| Neural network     | PyTorch          |
| Numerical operations | NumPy          |
| Training visualization | Matplotlib / IPython.display |

 B. Project Structure

```
├── agent.py               # RL agent: state extraction, epsilon-greedy policy, training loop
├── game.py                 # AI-controlled Snake environment and reward logic
├── model.py                 # Q-network architecture and Bellman-update trainer
├── helper.py                 # Live plotting of training scores
├── snake_game_human.py        # Manually playable baseline (arrow-key control)
└── arial.ttf                   # Font asset used for in-game score rendering
```

C. Installation

```bash
pip install torch numpy pygame matplotlib ipython
```

 D. Usage

To train the agent from scratch:

```bash
python agent.py
```

Training progress (per-episode score and running mean score) is plotted live via `helper.py`. The network's best-performing weights are checkpointed whenever a new high score is achieved.

To play the game manually as a baseline reference:

```bash
python snake_game_human.py
```

V. Results

As training progresses across episodes, the agent's score and the corresponding moving average exhibit an upward trend, reflecting policy improvement driven by experience replay and the decaying exploration rate. Early episodes are dominated by random exploration and frequent collisions; later episodes show consistent food-seeking behavior with substantially reduced self-collision frequency.

VI. Conclusion and Future Work

This project demonstrates that a relatively small feedforward network, paired with a compact engineered state representation, is sufficient to learn competent Snake-playing behavior under standard Deep Q-Learning. Potential extensions include:

- Replacing the engineered feature vector with raw pixel input processed by a convolutional network
- Implementing Double DQN or prioritized experience replay to improve learning stability
- Systematic hyperparameter tuning (γ, ε-decay schedule, hidden-layer size)
- Benchmarking against alternative algorithms such as Proximal Policy Optimization (PPO)
