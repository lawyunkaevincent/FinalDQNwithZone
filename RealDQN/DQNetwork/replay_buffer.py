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
        )


def _pad_state_batch(states: Sequence[np.ndarray]) -> np.ndarray:
    max_cands = max(s.shape[0] for s in states)
    feat_dim = states[0].shape[1]
    out = np.zeros((len(states), max_cands, feat_dim), dtype=np.float32)
    for i, s in enumerate(states):
        out[i, : s.shape[0], :] = s
    return out
