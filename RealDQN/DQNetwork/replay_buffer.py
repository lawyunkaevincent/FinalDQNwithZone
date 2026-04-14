from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch


# ---------------------------------------------------------------------------
# N-step return buffer
# ---------------------------------------------------------------------------

class NStepBuffer:
    """
    Converts 1-step transitions into N-step return transitions before they
    enter the main ReplayBuffer.

    For each step t, once N future rewards are known:
        G_t = r_t + γ·r_{t+1} + … + γ^{N-1}·r_{t+N-1}
    The stored transition is (s_t, a_t, G_t, s_{t+N}, done_{t+N}).

    At episode boundaries (done=True), the remaining buffered transitions are
    flushed with a shorter-than-N horizon (the episode ended early).

    Usage in the training loop:
        n_buf = NStepBuffer(n_steps=5, gamma=0.95)
        ...
        n_buf.push(Transition(state, action, reward, next_state, done))
        for t in n_buf.drain_ready():
            replay.add(t)
        # After the episode loop, drain any remaining transitions:
        for t in n_buf.drain_ready():
            replay.add(t)

    The Q-target must then use γ^N instead of γ:
        target = G_t + γ^N · (1 − done) · max Q(s_{t+N})
    Pass n_steps to DQNAgent.train_step so it applies the correct exponent.
    """

    def __init__(self, n_steps: int, gamma: float) -> None:
        self.n_steps = n_steps
        self.gamma = gamma
        self._pending: deque[Transition] = deque()
        self._ready: list[Transition] = []

    # ------------------------------------------------------------------

    def push(self, t: Transition) -> None:
        """Add a 1-step transition. Call drain_ready() afterwards."""
        self._pending.append(t)
        if t.done:
            self._flush_episode()
        elif len(self._pending) >= self.n_steps:
            self._emit_oldest()

    def drain_ready(self) -> list[Transition]:
        """Return all completed N-step transitions and clear the list."""
        ready = self._ready
        self._ready = []
        return ready

    # ------------------------------------------------------------------

    def _emit_oldest(self) -> None:
        """Emit an N-step transition rooted at the oldest pending entry."""
        buf = list(self._pending)
        G = sum((self.gamma ** k) * buf[k].reward for k in range(self.n_steps))
        last = buf[self.n_steps - 1]
        self._ready.append(Transition(
            state=buf[0].state,
            action_index=buf[0].action_index,
            reward=G,
            next_state=last.next_state,
            done=last.done,
        ))
        self._pending.popleft()

    def _flush_episode(self) -> None:
        """Episode ended — emit all remaining pending transitions with shorter horizons."""
        buf = list(self._pending)
        n = len(buf)
        for start in range(n):
            G = sum((self.gamma ** k) * buf[start + k].reward for k in range(n - start))
            self._ready.append(Transition(
                state=buf[start].state,
                action_index=buf[start].action_index,
                reward=G,
                next_state=None,   # episode ended, no valid next state
                done=True,
            ))
        self._pending.clear()


@dataclass
class Transition:
    state: np.ndarray
    action_index: int
    reward: float
    next_state: np.ndarray | None
    done: bool


@dataclass
class ReplayBatch:
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    next_state_exists: torch.Tensor
    dones: torch.Tensor
    weights: torch.Tensor        # importance-sampling weights (PER)
    indices: np.ndarray           # buffer indices (for priority update)


# ---------------------------------------------------------------------------
# Sum-tree for O(log N) proportional sampling
# ---------------------------------------------------------------------------

class SumTree:
    """Binary sum-tree supporting O(log N) proportional sampling and update."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity, dtype=np.float64)
        self.data: list[Transition | None] = [None] * capacity
        self.write_idx = 0
        self.size = 0

    def _propagate(self, idx: int, change: float) -> None:
        parent = idx >> 1
        self.tree[parent] += change
        if parent > 1:
            self._propagate(parent, change)

    def _retrieve(self, idx: int, s: float) -> int:
        left = 2 * idx
        right = left + 1
        if left >= 2 * self.capacity:
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        return self._retrieve(right, s - self.tree[left])

    @property
    def total(self) -> float:
        return self.tree[1]

    def add(self, priority: float, data: Transition) -> None:
        idx = self.write_idx + self.capacity
        self.data[self.write_idx] = data
        self.update(idx, priority)
        self.write_idx = (self.write_idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def update(self, idx: int, priority: float) -> None:
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s: float) -> tuple[int, float, Transition]:
        idx = self._retrieve(1, s)
        data_idx = idx - self.capacity
        return idx, self.tree[idx], self.data[data_idx]


# ---------------------------------------------------------------------------
# Prioritized Experience Replay buffer
# ---------------------------------------------------------------------------

class PrioritizedReplayBuffer:
    """
    Proportional prioritized experience replay (Schaul et al., 2016).

    Priorities are based on TD-error: transitions with higher prediction
    error are sampled more frequently, improving sample efficiency.

    Args:
        capacity: maximum buffer size
        alpha: prioritization exponent (0 = uniform, 1 = full prioritization)
        beta_start: initial importance-sampling correction (annealed to 1.0)
        beta_frames: number of sampling calls over which beta anneals to 1.0
        eps: small constant added to TD-error to avoid zero priority
    """

    def __init__(
        self,
        capacity: int = 50000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100000,
        eps: float = 1e-6,
    ):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.eps = eps
        self._frame = 0
        self._max_priority = 1.0

    def __len__(self) -> int:
        return self.tree.size

    @property
    def beta(self) -> float:
        """Current importance-sampling exponent (annealed linearly to 1.0)."""
        progress = min(1.0, self._frame / max(1, self.beta_frames))
        return self.beta_start + (1.0 - self.beta_start) * progress

    def add(self, transition: Transition) -> None:
        """Add with max priority so new transitions are sampled at least once."""
        priority = self._max_priority ** self.alpha
        self.tree.add(priority, transition)

    def sample(self, batch_size: int, device: torch.device) -> ReplayBatch:
        self._frame += 1
        indices = np.empty(batch_size, dtype=np.int64)
        priorities = np.empty(batch_size, dtype=np.float64)
        transitions: list[Transition] = []

        segment = self.tree.total / batch_size
        for i in range(batch_size):
            lo = segment * i
            hi = segment * (i + 1)
            s = random.uniform(lo, hi)
            idx, prio, data = self.tree.get(s)
            indices[i] = idx
            priorities[i] = prio
            transitions.append(data)

        # Importance-sampling weights
        probs = priorities / (self.tree.total + 1e-10)
        N = len(self)
        weights = (N * probs) ** (-self.beta)
        weights /= weights.max()  # normalize so max weight = 1

        states = _pad_state_batch([t.state for t in transitions])
        next_states = _pad_state_batch([
            t.next_state if t.next_state is not None
            else np.zeros((1, transitions[0].state.shape[1]), dtype=np.float32)
            for t in transitions
        ])
        next_exists = np.asarray(
            [0.0 if t.next_state is None else 1.0 for t in transitions],
            dtype=np.float32,
        )

        return ReplayBatch(
            states=torch.from_numpy(states).to(device),
            actions=torch.tensor([t.action_index for t in transitions], dtype=torch.int64, device=device),
            rewards=torch.tensor([t.reward for t in transitions], dtype=torch.float32, device=device),
            next_states=torch.from_numpy(next_states).to(device),
            next_state_exists=torch.from_numpy(next_exists).to(device),
            dones=torch.tensor([1.0 if t.done else 0.0 for t in transitions], dtype=torch.float32, device=device),
            weights=torch.from_numpy(weights.astype(np.float32)).to(device),
            indices=indices,
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """Update priorities based on absolute TD-errors."""
        for idx, td in zip(indices, td_errors):
            priority = (abs(td) + self.eps) ** self.alpha
            self._max_priority = max(self._max_priority, priority)
            self.tree.update(int(idx), priority)


# ---------------------------------------------------------------------------
# Uniform replay buffer (kept for backward compatibility)
# ---------------------------------------------------------------------------

class ReplayBuffer:
    def __init__(self, capacity: int = 50000):
        self.capacity = int(capacity)
        self.buffer: deque[Transition] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self.buffer)

    def add(self, transition: Transition) -> None:
        self.buffer.append(transition)

    def sample(self, batch_size: int, device: torch.device) -> ReplayBatch:
        batch = random.sample(self.buffer, batch_size)
        states = _pad_state_batch([t.state for t in batch])
        next_states = _pad_state_batch([
            t.next_state if t.next_state is not None else np.zeros((1, batch[0].state.shape[1]), dtype=np.float32)
            for t in batch
        ])
        next_exists = np.asarray([0.0 if t.next_state is None else 1.0 for t in batch], dtype=np.float32)
        return ReplayBatch(
            states=torch.from_numpy(states).to(device),
            actions=torch.tensor([t.action_index for t in batch], dtype=torch.int64, device=device),
            rewards=torch.tensor([t.reward for t in batch], dtype=torch.float32, device=device),
            next_states=torch.from_numpy(next_states).to(device),
            next_state_exists=torch.from_numpy(next_exists).to(device),
            dones=torch.tensor([1.0 if t.done else 0.0 for t in batch], dtype=torch.float32, device=device),
            weights=torch.ones(batch_size, device=device),
            indices=np.zeros(batch_size, dtype=np.int64),
        )


def _pad_state_batch(states: Sequence[np.ndarray]) -> np.ndarray:
    max_cands = max(s.shape[0] for s in states)
    feat_dim = states[0].shape[1]
    out = np.zeros((len(states), max_cands, feat_dim), dtype=np.float32)
    for i, s in enumerate(states):
        out[i, : s.shape[0], :] = s
    return out
