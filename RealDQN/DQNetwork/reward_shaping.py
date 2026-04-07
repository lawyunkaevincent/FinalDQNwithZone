"""
Reward shaping for DQN training.

PRIMARY objective: minimise avg_wait_until_pickup and avg_excess_ride_time.
All other metrics are secondary.

v3 — Per-passenger reward (replaces v2):
    The reward is now directly based on the predicted per-passenger wait
    and excess ride time for the chosen action.  This aligns the reward
    signal with the evaluation metrics so "higher reward" always means
    "lower avg_wait and avg_excess_ride".

    Signal budget (typical magnitude at 300s excess wait, 200s excess ride):
        wait_penalty       ≈ 1.5   (dominant — per-passenger predicted wait)
        ride_penalty       ≈ 1.0   (strong — per-passenger excess ride)
        system_pressure    ≈ 0.3-1 (prevents greedy "private taxi" strategy)
        overload           ≈ 0-1   (guard rail for taxi stop count)
        defer/existing     ≈ 0-0.3 (minor)
        completion         ≈ 0.3   (small positive offset)
"""
from __future__ import annotations

import math


def compute_shaped_reward_v2(
    accumulator,
    elapsed_time: float,
    chosen_is_defer: bool,
    chosen_candidate=None,
    request=None,
    requests_dict=None,  # kept for API compatibility
) -> float:
    """
    Per-passenger reward focused on minimising avg_wait_until_pickup and
    avg_excess_ride_time as the PRIMARY objectives.

    Every term is derived from the action the agent just took (per-passenger),
    not from system-wide accumulator rates.  This ensures that "higher reward"
    directly corresponds to "lower wait + lower excess ride".
    """

    # ────────────────────────────────────────────────────────
    # 1. PER-PASSENGER WAIT PENALTY — PRIMARY dominant signal
    #    Directly penalises the predicted wait for the passenger
    #    affected by this decision.  Normalised by 300s so the
    #    penalty ≈ 1.0 when the passenger waits 300s.
    # ────────────────────────────────────────────────────────
    wait_penalty = 0.0
    excess_ride_penalty = 0.0

    if chosen_candidate is not None and not getattr(chosen_candidate, 'is_defer', True):
        if request is not None:
            predicted_wait = max(0.0, chosen_candidate.pickup_eta_new - request.request_time)
            # Reduced from 1.5 → 1.0: wait is already 47% better than benchmark,
            # freeing budget for excess ride improvement.
            # Scale: 0 at 0s, 1.0 at 300s, 2.0 at 600s
            wait_penalty = 1.1 * (predicted_wait / 300.0)

        # ────────────────────────────────────────────────────
        # 2. PER-PASSENGER EXCESS RIDE PENALTY — PRIMARY signal
        #    Penalises only the detour beyond the direct travel time.
        #    Increased from 1.0 → 2.0: excess ride is 20% worse than
        #    benchmark so this now has 3x the per-second weight of wait,
        #    pushing the agent to prefer low-detour insertions.
        # ────────────────────────────────────────────────────
        if request is not None and request.direct_travel_time > 0:
            predicted_ride = chosen_candidate.dropoff_eta_new - chosen_candidate.pickup_eta_new
            excess_ride = max(0.0, predicted_ride - request.direct_travel_time)
            excess_ride_penalty = 3.0 * (excess_ride / 200.0)

    # ────────────────────────────────────────────────────────
    # 3. EXISTING PASSENGER DELAY (secondary)
    #    Small penalty for delay imposed on passengers already
    #    in the taxi — keeps the agent from harming others.
    # ────────────────────────────────────────────────────────
    existing_delay_penalty = 0.0
    if chosen_candidate is not None and not getattr(chosen_candidate, 'is_defer', True):
        existing_delay_penalty = 0.1 * (chosen_candidate.max_existing_delay / 300.0)

    # ────────────────────────────────────────────────────────
    # 4. TAXI OVERLOAD PENALTY (guard rail)
    #    Superlinear penalty when taxi has >4 stops — prevents
    #    piling that causes the high excess ride times.
    # ────────────────────────────────────────────────────────
    overload_penalty = 0.0
    if chosen_candidate is not None and not getattr(chosen_candidate, 'is_defer', True):
        n_stops = len(getattr(chosen_candidate, 'resulting_stops', []))
        if n_stops > 4:
            overload_penalty = 0.05 * (n_stops - 4) ** 1.5

    # ────────────────────────────────────────────────────────
    # 5. SYSTEM PRESSURE PENALTY (prevents greedy "private taxi")
    #    Without this, the agent learns to always pick the nearest
    #    idle taxi for a direct ride (zero detour), ignoring the
    #    fact that 20 other passengers are still waiting.
    #    This small term penalises decisions made while many
    #    passengers are still pending — it makes the agent prefer
    #    ride-sharing (accept some detour) over hogging an idle taxi.
    #    Scaled so it's noticeable but never dominates the primary
    #    per-passenger wait/ride signals.
    # ────────────────────────────────────────────────────────
    t = max(elapsed_time, 1.0)
    pending_rate = accumulator.wait_cost / t  # pending-passengers × seconds
    system_pressure_penalty = 0.3 * math.sqrt(max(0.0, pending_rate))

    # ────────────────────────────────────────────────────────
    # 6. DEFER PENALTY (minor)
    # ────────────────────────────────────────────────────────
    defer_penalty = 0.3 if chosen_is_defer else 0.0

    # ────────────────────────────────────────────────────────
    # 7. COMPLETION BONUS (small positive offset)
    #    Keeps reward from being purely negative.  Small so it
    #    cannot outweigh the wait/ride penalties.
    # ────────────────────────────────────────────────────────
    quality_bonus = 0.3 * accumulator.completed_dropoffs

    reward = (
        quality_bonus
        - wait_penalty
        - excess_ride_penalty
        - existing_delay_penalty
        - overload_penalty
        - system_pressure_penalty
        - defer_penalty
    )
    return reward


def compute_shaped_reward(
    accumulator,
    elapsed_time: float,
    chosen_is_defer: bool,
) -> float:
    """
    ORIGINAL reward function — kept for backward compatibility.
    Use compute_shaped_reward_v2 for new training runs.
    """
    t = max(elapsed_time, 1.0)

    raw_wait = accumulator.wait_cost / t
    wait_penalty = 0.3 * min(raw_wait, 10.0)

    raw_ride = accumulator.ride_cost / t
    ride_penalty = 0.2 * min(raw_ride, 10.0)

    raw_empty = accumulator.empty_dist_cost / t
    empty_penalty = 0.0005 * min(raw_empty, 100.0)

    defer_penalty = 0.3 if chosen_is_defer else 0.0

    completion_bonus = 2.0 * accumulator.completed_dropoffs

    return completion_bonus - wait_penalty - ride_penalty - empty_penalty - defer_penalty