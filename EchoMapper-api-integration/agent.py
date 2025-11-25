# agent.py

import numpy as np
import random
from typing import Dict, Optional

class QLearningAgent:
    ACTIONS = ["N", "E", "S", "W"]

    def __init__(self,
                 grid_size: int = 40,
                 alpha: float = 0.1,
                 gamma: float = 0.99,
                 eps_start: float = 1.0,
                 eps_min: float = 0.05,
                 eps_decay: float = 0.995):
        self.grid_size = grid_size
        self.n_states = grid_size * grid_size
        self.n_actions = len(self.ACTIONS)

        # Q-table
        self.Q = np.zeros((self.n_states, self.n_actions))
        self.alpha = alpha
        self.gamma = gamma

        # Exploration
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.state_eps = np.full(self.n_states, eps_start)
        self.state_visits = np.zeros(self.n_states, dtype=int)

        # ✨ Trap positions
        self.trap_positions = set()

        # ✨ Goal position
        self.goal_position: Optional[tuple[int, int]] = None  # (y,x)

    def state_to_idx(self, s: Dict[str, any]) -> int:
        x = int(s["x"])
        y = int(s["y"])
        return y * self.grid_size + x

    def idx_to_state(self, idx: int) -> Dict[str, int]:
        y = idx // self.grid_size
        x = idx % self.grid_size
        return {"x": x, "y": y}

    def choose_action(self, state_idx: int) -> int:
        eps = self.state_eps[state_idx]

        if random.random() < eps:
            # Exploration: pick a random safe move if possible
            state = self.idx_to_state(state_idx)
            safe_actions = []

            for action_idx, action in enumerate(self.ACTIONS):
                next_x, next_y = state["x"], state["y"]

                if action == "N":
                    next_y -= 1
                elif action == "S":
                    next_y += 1
                elif action == "E":
                    next_x += 1
                elif action == "W":
                    next_x -= 1

                # Make sure move stays inside the grid
                if not (0 <= next_x < self.grid_size and 0 <= next_y < self.grid_size):
                    continue

                # Avoid stepping into known traps
                if (next_y, next_x) in self.trap_positions:
                    continue

                safe_actions.append(action_idx)

            if safe_actions:
                return random.choice(safe_actions)
            else:
                # No safe move found, pick completely random move
                return random.randrange(self.n_actions)

        # Exploitation: Bias toward goal if known
        if self.goal_position is not None:
            state = self.idx_to_state(state_idx)

            best_action = None
            best_distance = float('inf')

            for action_idx, action in enumerate(self.ACTIONS):
                next_x, next_y = state["x"], state["y"]

                if action == "N":
                    next_y -= 1
                elif action == "S":
                    next_y += 1
                elif action == "E":
                    next_x += 1
                elif action == "W":
                    next_x -= 1

                if not (0 <= next_x < self.grid_size and 0 <= next_y < self.grid_size):
                    continue

                if (next_y, next_x) in self.trap_positions:
                    continue  # Avoid traps even during goal-chasing

                dy = abs(self.goal_position[0] - next_y)
                dx = abs(self.goal_position[1] - next_x)
                distance = dy + dx

                if distance < best_distance:
                    best_distance = distance
                    best_action = action_idx

            if best_action is not None:
                return best_action

        # Fall back to Q-table greedy action
        return int(np.argmax(self.Q[state_idx]))


    def update(self, s_idx: int, action: int, reward: float, s2_idx: int):
        best_next = np.max(self.Q[s2_idx])
        td_error = reward + self.gamma * best_next - self.Q[s_idx, action]
        self.Q[s_idx, action] += self.alpha * td_error

        self.state_visits[s_idx] += 1
        self._decay_state_epsilon(s_idx)

    def _decay_state_epsilon(self, state_idx: int):
        new_eps = self.state_eps[state_idx] * self.eps_decay
        self.state_eps[state_idx] = max(self.eps_min, new_eps)

    def mark_trap(self, state_idx: int):
        state = self.idx_to_state(state_idx)
        self.trap_positions.add((state["y"], state["x"]))  # (y,x)

    def mark_goal(self, state_idx: int):
        state = self.idx_to_state(state_idx)
        self.goal_position = (state["y"], state["x"])  # (y,x)
        print(f"[Info] Goal position recorded at (y={state['y']}, x={state['x']})")

    def save(self, path: str):
        import os, pickle
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "Q": self.Q,
                "state_eps": self.state_eps,
                "trap_positions": list(self.trap_positions),
                "goal_position": self.goal_position
            }, f)

    def load(self, path: str):
        import os, pickle
        if os.path.isfile(path):
            with open(path, "rb") as f:
                data = pickle.load(f)
                self.Q = data.get("Q", self.Q)
                self.state_eps = data.get("state_eps", self.state_eps)
                trap_pos = data.get("trap_positions", [])
                self.trap_positions = set(tuple(p) for p in trap_pos)
                self.goal_position = data.get("goal_position", None)
                print("Current epsilons:")
                print(self.state_eps)
                print("Known traps:")
                print(self.trap_positions)
                print("Known goal:")
                print(self.goal_position)
