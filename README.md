# Warehouse Shelf Restocking RL Environment

A Gymnasium-compatible reinforcement learning environment modeling a three-stage warehouse restocking problem: **inventory allocation**, **pallet dispatch**, and **aisle navigation & shelf restocking** under configurable stochastic disturbances and optional partial observability.

## Episode Rollout

![Q-Learning Episode Rollout](q_learning_rollout.gif)

## Project Structure

- **`WarehouseRestock.py`** — Core Gymnasium environment (`WarehouseRestockEnv`) and modular layout builder (`WarehouseRestockEnv.from_aisles`), including exact MDP transition precomputation (`env.P`), action masking, dynamic obstacles, stochastic box arrivals, and optional partial observability (`ACTION_LOOKUP`).
- **`WarehouseVisualizer.py`** — Decoupled 2D Pygame renderer (`WarehouseVisualizer`, `run_visual_episode`) supporting `human` and `rgb_array` modes with zero overhead during headless training.
- **`main.ipynb`** — Experiments, baseline heuristics (Random, Greedy), tabular RL algorithms (Q-Learning, SARSA, Value Iteration), and evaluation plots.
- **`images/`** — Top-down sprites used by the Pygame visualizer (forklift, pallets, crates, cones, worker).
- **`results/`** — Saved experiment figures.
- **`proposal/`** — Project proposal documents.

## Quick Start

### Dependencies
```bash
pip install gymnasium numpy pygame
```

### Example Usage
```python
from WarehouseRestock import WarehouseRestockEnv

env = WarehouseRestockEnv.from_aisles(
    num_aisles=2,
    aisle_length=3,
    total_boxes=3,
    dynamic_obstacle_prob=0.3,
    box_arrival_prob=0.5,
    noise_prob=0.1,
    render_mode="human",  # None, "ansi", "human", or "rgb_array"
)

obs, info = env.reset(seed=42)
done = False
while not done:
    valid_actions = [i for i, m in enumerate(info["action_mask"]) if m]
    action = valid_actions[0]  # replace with your policy
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

env.close()
```

### Notebook Configuration (`ENV_CONFIG` in `main.ipynb`)

The first cell of `main.ipynb` defines `ENV_CONFIG`, which controls the warehouse layout, inventory, disturbances, and observability across all experiments. When `partial_observability=True`, box and pallet destinations are hidden until `Lookup` is called, so **Value Iteration is automatically skipped** (since it requires full state observability) and only model-free algorithms (Q-Learning and SARSA) are trained:

```python
ENV_CONFIG = dict(
    num_aisles=2,
    aisle_length=3,
    shelf_locations=((2, 0), (3, 4)),
    total_boxes=3,
    num_pallets=2,
    pallet_capacity=2,
    obstacles=((3, 1),),
    dynamic_obstacle_prob=0.3,
    box_arrival_prob=0.5,
    delay_penalty=-0.1,
    noise_prob=0.1,
    noise_magnitude=1,
    partial_observability=True,
)
```
