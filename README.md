# RL-Lunar-Lander

## Overview

The **RL-Lunar-Lander** project focuses on training a reinforcement learning agent to successfully land a lunar module in the **LunarLander-v2** environment (from the OpenAI/Gymnasium Box2D suite).  
The objective is to control the lander so that it descends from above, touches down softly on the landing pad with both legs, and remains stable — minimizing fuel usage while avoiding crashes or drifting off-screen.

![This is an image](./LunarLander-v2.png)

### Action Space

The agent has a discrete action space of **4 possible actions**:

| Action | Description                                                  |
| :----- | :----------------------------------------------------------- |
| `0`    | Do nothing                                                   |
| `1`    | Fire left orientation engine (tilts the lander to the right) |
| `2`    | Fire main engine (applies upward thrust)                     |
| `3`    | Fire right orientation engine (tilts the lander to the left) |

### Observation Space

At each timestep, the environment provides an **8-dimensional continuous state vector** representing the current situation of the lander:

| Index | Variable            | Description                                                        |
| :---- | :------------------ | :----------------------------------------------------------------- |
| 1     | `x`                 | Horizontal position of the lander                                  |
| 2     | `y`                 | Vertical position of the lander                                    |
| 3     | `v_x`               | Horizontal velocity                                                |
| 4     | `v_y`               | Vertical velocity                                                  |
| 5     | `θ`                 | Angle (orientation) of the lander                                  |
| 6     | `ω`                 | Angular velocity (rotation speed)                                  |
| 7     | `leg_left_contact`  | Boolean flag — whether the left leg is in contact with the ground  |
| 8     | `leg_right_contact` | Boolean flag — whether the right leg is in contact with the ground |

These states allow the agent to understand both its position and dynamic condition in order to choose appropriate actions.

### Reward Structure

Rewards are designed to encourage **safe and fuel-efficient landings** while penalizing **crashes or excessive engine usage**:

| Condition                               | Reward / Penalty               |
| :-------------------------------------- | :----------------------------- |
| Reaching and resting on the landing pad | **+100 ~ +140 points**         |
| Each leg touching the ground            | **+10 points**                 |
| Firing the main engine (per frame)      | **−0.3 points**                |
| Firing a side engine (per frame)        | **−0.03 points**               |
| Crashing                                | **−100 points**                |
| Coming to rest safely after landing     | **+100 points**                |
| Environment considered “solved”         | Average score **≥ 200 points** |

---

## Methods

### 1. Policy Gradient

The **Policy Gradient** method directly optimizes a parameterized policy π<sub>θ</sub>(a|s) to maximize the expected cumulative reward.  
It does not learn a value function explicitly; instead, it updates the policy in the direction that increases the likelihood of actions that produced higher returns.

**Procedure**

1. Collect trajectories of $(s_t, a_t, r_t)$.
2. Compute returns for each timestep:

$$
G_t = \sum_{k=0}^{T-t} \gamma^{k}\, r_{t+k}
$$

3. Update parameters using REINFORCE:

$$
\nabla_\theta J(\theta) \approx \sum_t G_t \, \nabla_\theta \log \pi_\theta(a_t \mid s_t)
$$

**Objective (maximize):**

$$
J(\theta) = \mathbb{E}_{\pi_\theta}\!\left[\, G_t \cdot \log \pi_\theta(a_t \mid s_t) \right]
$$

---

### 2. Actor-Critic

The **Actor-Critic** framework combines:

- **Actor**: policy π<sub>θ</sub>(a|s) that decides actions.
- **Critic**: value function V<sub>w</sub>(s) that estimates the quality of states.

The Critic provides a **baseline** to reduce variance via the **advantage**:

$$
A_t = G_t - V_w(s_t)
$$

**Actor update (maximize):**

$$
\nabla_\theta J(\theta) \approx \sum_t A_t \, \nabla_\theta \log \pi_\theta(a_t \mid s_t)
$$

**Critic loss (minimize):**

$$
L_{\text{value}}(w) = \sum_t \big( V_w(s_t) - G_t \big)^2
$$

---

## Techniques Used

### Two RL Algorithms

This project implemented two reinforcement learning algorithms — **Policy Gradient** and **Actor-Critic** — on the _LunarLander-v2_ environment.

### Wider Neural Networks

Increased network capacity to improve policy representation and stability during training.

```python
class PolicyGradientNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 96)
        self.fc2 = nn.Linear(96, 96)
        self.fc3 = nn.Linear(96, 4)

    def forward(self, state):
        hid = torch.tanh(self.fc1(state))
        hid = torch.tanh(self.fc2(hid))
        return F.softmax(self.fc3(hid), dim=-1)
```

```python
class ActorCriticNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.affine = nn.Sequential(
            nn.Linear(8, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.action_layer = nn.Linear(128, 4)
        self.critic_layer = nn.Linear(128, 1)

    def forward(self, state):
        hid = self.affine(state)
        action_prob = F.softmax(self.action_layer(hid), dim=-1)
        state_value = self.critic_layer(hid).squeeze(-1)
        return action_prob, state_value
```

### Adam Optimizer

Both models were trained using the **Adam** optimizer with a learning rate of 1e-3, which enabled faster and more stable convergence than traditional SGD.

### Return Normalization

Discounted returns were normalized within each batch to reduce variance in gradient estimates, leading to smoother policy updates and more stable training.

### More Batches and Episodes

Trained with more batches and episodes to collect richer experience and allow the policy to converge more stably and effectively.

### Best Model Selection

Saved a checkpoint after each batch and selected the model with the highest average test reward as the best-performing model.

---

## Results

| Metric               | Score        |
| :------------------- | :----------- |
| **Reward**           | **301**      |
| **Leaderboard Rank** | **1 / 1000** |

![This is an image](./result.png)

### Demo

![This is an image](./demo.gif)
