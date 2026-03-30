"""
MAPPO (Multi-Agent Proximal Policy Optimization) for PyQuaticus
====================================================================
Supports any team size from 1 to 4 via --team-size.

Architecture:
  - Decentralized Actors : one per blue agent (or shared), input = (OBS_DIM,)
  - Centralized Critic   : V_phi(o_0 || ... || o_{N-1}), input = (OBS_DIM * N,)
  - Red team             : always random (mirrors RandPolicy)

Agent ID convention (PyQuaticus):
  team_size=N  -->  blue: agent_0 ... agent_{N-1}
               -->  red:  agent_N ... agent_{2N-1}

Usage
-----
  python mappo_pyquaticus.py --team-size 2
  python mappo_pyquaticus.py --team-size 4 --reward-mode aggressive --iterations 200
  python mappo_pyquaticus.py --team-size 1 --shared-policy --iterations 100
"""

import argparse
import logging
import os
import time
from collections import defaultdict
from typing import Any
import pandas as pd
from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import optuna

from pyquaticus import pyquaticus_v0
from pyquaticus.config import config_dict_std
from pyquaticus.structs import Team
import pyquaticus.utils.rewards as rew

from pyquaticus.base_policies.base_combined import Heuristic_CTF_Agent

from scenario_init import random_reset


# ─────────────────────────────────────────────────────────────────────────────
#  Fixed constants  (obs / action space never change with team size)
# ─────────────────────────────────────────────────────────────────────────────

DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ACT_DIM        = 17     # discrete action count

# PPO / MAPPO hyper-parameters
HIDDEN_SIZE    = 256
# ROLLOUT_LEN    = 512
# N_EPOCHS       = 10
# MINIBATCH_SIZE = 256
# GAMMA          = 0.99
# GAE_LAMBDA     = 0.95
# CLIP_EPS       = 0.2
# VF_COEF        = 0.5
# ENT_COEF       = 0.01
# MAX_GRAD_NORM  = 10.0
# LR_ACTOR       = 5e-4
# LR_CRITIC      = 5e-4

ROLLOUT_LEN = 1834
N_EPOCHS = 14
MINIBATCH_SIZE = 292
GAMMA = 0.9827143484217683
GAE_LAMBDA = 0.904777311063646
CLIP_EPS = 0.2574571457595208
VF_COEF = 0.5632151627917149
ENT_COEF = 0.012890344769349745
MAX_GRAD_NORM = 10.291787126765154
LR_ACTOR = 0.000619245460675116
LR_CRITIC = 0.00031886908910751656


ITERATION_COUNTER = 0  # global iteration counter for optuna reporting
# ─────────────────────────────────────────────────────────────────────────────
#  Runtime agent-list helpers  (depend on team_size, computed at startup)
# ─────────────────────────────────────────────────────────────────────────────

def make_agent_lists(team_size: int) -> tuple[list[str], list[str]]:
    """
    Return (blue_agents, red_agents) for a given team_size.

    PyQuaticus names agents sequentially: blue = [agent_0 .. agent_{N-1}],
    red = [agent_N .. agent_{2N-1}].
    """
    if not 1 <= team_size <= 4:
        raise ValueError(f"team_size must be 1–4, got {team_size}")
    blue = [f"agent_{i}"          for i in range(team_size)]
    red  = [f"agent_{team_size + i}" for i in range(team_size)]
    return blue, red


# ─────────────────────────────────────────────────────────────────────────────
#  Reward functions  (verbatim from PPO baseline)
# ─────────────────────────────────────────────────────────────────────────────

from typing import Any
import numpy as np
from pyquaticus.structs import Team


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _team_index(team: Team) -> int:
    return int(team)


def _opponent_team(team: Team) -> Team:
    return Team.RED_TEAM if team == Team.BLUE_TEAM else Team.BLUE_TEAM


def _safe_array(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _safe_distance(a: Any, b: Any) -> float:
    return float(np.linalg.norm(_safe_array(a) - _safe_array(b)))


def _lookup_counter(container: Any, key: Any) -> float:
    candidates = [key]
    if hasattr(key, "value"):
        candidates.append(key.value)
    try:
        candidates.append(int(key))
    except Exception:
        pass
    for candidate in candidates:
        try:
            return float(container[candidate])
        except Exception:
            continue
    return 0.0


def _counter_delta(state, prev_state, key, idx) -> float:
    current  = _lookup_counter(state[key], idx)
    previous = current if prev_state is None else _lookup_counter(prev_state[key], idx)
    return current - previous


def _bool_delta(state, prev_state, key, idx) -> int:
    current  = int(bool(state[key][idx]))
    previous = current if prev_state is None else int(bool(prev_state[key][idx]))
    return current - previous


def _base_sparse_reward(agent_id, team, agents, state, prev_state) -> float:
    """
    Lightweight sparse signal shared by all roles.
    Avoids double-counting: role functions must NOT re-add these deltas.
    """
    agent_idx = agents.index(agent_id)
    team_idx  = _team_index(team)
    opp_idx   = _team_index(_opponent_team(team))
    reward    = 0.0

    if _bool_delta(state, prev_state, "agent_oob", agent_idx) > 0:
        reward -= 1.0

    reward += 0.25 * _counter_delta(state, prev_state, "grabs",    team_idx)
    reward -= 0.25 * _counter_delta(state, prev_state, "grabs",    opp_idx)
    reward += 1.00 * _counter_delta(state, prev_state, "captures", team_idx)
    reward -= 1.00 * _counter_delta(state, prev_state, "captures", opp_idx)
    return float(reward)


# ──────────────────────────────────────────────────────────────────────────────
# Aggressive reward
# ──────────────────────────────────────────────────────────────────────────────

# Loitering detection: tracks recent positions per-agent across calls.
# Format: { agent_id: deque of (x, y) }
from collections import deque
_loiter_history: dict = {}
_LOITER_WINDOW  = 15   # steps to look back
_LOITER_RADIUS  = 0.30 # metres — if all recent positions fit in this circle → loitering
_SPIN_WINDOW    = 6    # steps to look back for spin detection
_SPIN_THRESHOLD = 180  # cumulative heading change (°) while nearly stationary → spinning

_heading_history: dict = {}  # { agent_id: deque of headings }


def _angle_diff(a: float, b: float) -> float:
    """Signed shortest angular distance between two headings (degrees)."""
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def _detect_loiter(agent_id: str, pos: np.ndarray, speed: float) -> float:
    """
    Returns a penalty scalar in [0, 1] if the agent has been loitering.
    0 = moving normally, 1 = full loiter penalty earned.
    """
    hist = _loiter_history.setdefault(agent_id, deque(maxlen=_LOITER_WINDOW))
    hist.append(pos.copy())

    if len(hist) < _LOITER_WINDOW:
        return 0.0

    positions = np.array(hist)
    center    = positions.mean(axis=0)
    max_dist  = float(np.max(np.linalg.norm(positions - center, axis=1)))

    if max_dist < _LOITER_RADIUS:
        # All recent positions cluster tightly → definite loiter
        return 1.0
    return 0.0


def _detect_spin(agent_id: str, heading: float, speed: float) -> float:
    """
    Returns a penalty scalar in [0, 1] if the agent is spinning in place
    (accumulating large heading change while moving very slowly).
    """
    hist = _heading_history.setdefault(agent_id, deque(maxlen=_SPIN_WINDOW))
    hist.append(heading)

    if speed > 0.05 or len(hist) < _SPIN_WINDOW:
        return 0.0

    total_turn = sum(
        _angle_diff(hist[i], hist[i - 1]) for i in range(1, len(hist))
    )
    if total_turn > _SPIN_THRESHOLD:
        return 1.0
    return 0.0


def aggressive_reward(
    agent_id, team, agents, agent_inds_of_team, state, prev_state,
    env_size, agent_radius, catch_radius, scrimmage_coords, max_speeds, tagging_cooldown,
) -> float:
    """
    Optimised for the flag-runner / attacker role.

    Design goals
    ────────────
    • Strong reward for grabbing the enemy flag and bringing it home.
    • Persistent penalty for camping own side without the flag.
    • Hard penalty on getting tagged (especially while carrying).
    • Loiter / spin detection: sustained punishment for doing nothing useful.
    • Shaping toward enemy flag (approach) and own home (carry-back).
    • Deep-territory bonus: reward pressing further into enemy half.
    • Speed pressure: bonus for maintaining high speed toward the objective.
    • Danger-awareness when on enemy territory without the flag.
    • Opportunistic tag bonus when defending on own side.
    • Scrimmage-crossing reward to incentivise committing to an attack.
    • Time-pressure escalation: rewards scale up as episode time shrinks.
    """
    agent_idx  = agents.index(agent_id)
    team_idx   = _team_index(team)
    opp_team   = _opponent_team(team)
    opp_idx    = _team_index(opp_team)
    max_speed  = float(max_speeds[agent_idx])

    # ── State unpacking ────────────────────────────────────────────────────────
    pos            = _safe_array(state["agent_position"][agent_idx])
    prev_pos       = pos if prev_state is None else _safe_array(prev_state["agent_position"][agent_idx])
    speed          = float(state["agent_speed"][agent_idx])          # BUG FIX: was state["speed"]
    heading        = float(state["agent_heading"][agent_idx])
    prev_heading   = heading if prev_state is None else float(prev_state["agent_heading"][agent_idx])

    has_flag       = bool(state["agent_has_flag"][agent_idx])
    prev_has_flag  = False if prev_state is None else bool(prev_state["agent_has_flag"][agent_idx])

    is_tagged      = bool(state["agent_is_tagged"][agent_idx])
    prev_is_tagged = False if prev_state is None else bool(prev_state["agent_is_tagged"][agent_idx])

    is_oob         = bool(state["agent_oob"][agent_idx])
    prev_is_oob    = False if prev_state is None else bool(prev_state["agent_oob"][agent_idx])
    on_own_side    = bool(state["agent_on_sides"][agent_idx])

    enemy_flag_pos = _safe_array(state["flag_position"][opp_idx])
    own_home_pos   = _safe_array(state["flag_home"][team_idx])
    opp_agent_inds = agent_inds_of_team[opp_team]

    # Scrimmage midpoint (used for deep-territory shaping)
    scrim_mid = (_safe_array(scrimmage_coords[0]) + _safe_array(scrimmage_coords[1])) * 0.5

    # Normalised field diagonal for distance normalisation
    field_diag = float(np.linalg.norm(_safe_array(env_size)))

    # ── Sparse base (captures, grabs, oob) ────────────────────────────────────
    reward = _base_sparse_reward(agent_id, team, agents, state, prev_state)

    # ──────────────────────────────────────────────────────────────────────────
    # 1. HARD PENALTIES — tagged or out of bounds
    # ──────────────────────────────────────────────────────────────────────────

    just_got_tagged = is_tagged and not prev_is_tagged
    if just_got_tagged:
        reward -= 1.50                  # one-shot event penalty
        if prev_has_flag:
            reward -= 1.50              # extra: dropped the flag while carrying

    just_oob = is_oob and not prev_is_oob
    if just_oob:
        reward -= 1.50
        if prev_has_flag:
            reward -= 1.00              # extra: dropped the flag going OOB

    if is_tagged:
        reward -= 0.30                  # per-step drain while walking home
        # Clear loiter history so we don't carry over stale data
        _loiter_history.pop(agent_id, None)
        _heading_history.pop(agent_id, None)
        return float(reward)            # skip all other incentives while tagged

    if is_oob:
        reward -= 0.50                  # per-step drain while OOB
        _loiter_history.pop(agent_id, None)
        _heading_history.pop(agent_id, None)
        return float(reward)

    # ──────────────────────────────────────────────────────────────────────────
    # 2. LOITERING & SPINNING — sustained punishment
    # ──────────────────────────────────────────────────────────────────────────
    # Only penalise when the agent is not in a justified stationary state
    # (i.e. not tagged, not OOB, and not standing on the enemy flag about to grab).

    near_enemy_flag = _safe_distance(pos, enemy_flag_pos) < 1.5 * catch_radius

    if not near_enemy_flag:
        loiter_penalty = _detect_loiter(agent_id, pos, speed)
        if loiter_penalty > 0:
            reward -= 0.60 * loiter_penalty   # up to -0.60/step for sustained loiter

        spin_penalty = _detect_spin(agent_id, heading, speed)
        if spin_penalty > 0:
            reward -= 0.80 * spin_penalty     # extra sting for spinning-in-place

        # Immediate per-step static penalty (no movement at all this step)
        step_dist = _safe_distance(pos, prev_pos)
        if step_dist < 0.01:
            reward -= 0.8                    # flat per-step "dead stop" penalty

    # ──────────────────────────────────────────────────────────────────────────
    # 3. CAMPING OWN SIDE — without flag
    # ──────────────────────────────────────────────────────────────────────────
    if on_own_side and not has_flag:
        # Scaled by how deep into own territory the agent is sitting.
        dist_from_scrim = _safe_distance(pos, scrim_mid)
        depth_factor    = min(dist_from_scrim / (0.5 * field_diag), 1.0)
        reward -= 0.06 + 0.06 * depth_factor   # -0.06 near scrim, up to -0.12 deep in own half

    # ──────────────────────────────────────────────────────────────────────────
    # 4. FLAG GRAB & CAPTURE — core objective rewards
    # ──────────────────────────────────────────────────────────────────────────

    just_grabbed = has_flag and not prev_has_flag
    if just_grabbed:
        reward += 1.50                  # personal grab bonus on top of team base

    cap_delta = _counter_delta(state, prev_state, "captures", team_idx)
    if cap_delta > 0:
        reward += 2.00 * cap_delta      # team capture bonus
        if prev_has_flag:
            reward += 2.00 * cap_delta  # personal delivery bonus

    # ──────────────────────────────────────────────────────────────────────────
    # 5. MOVEMENT SHAPING — approach & carry-back
    # ──────────────────────────────────────────────────────────────────────────

    if has_flag:
        # ── Carrying: close the gap to home ──────────────────────────────────
        dist_to_home   = _safe_distance(pos, own_home_pos)
        prev_dist_home = _safe_distance(prev_pos, own_home_pos)
        progress       = prev_dist_home - dist_to_home
        reward += 0.30 * progress

        # Speed bonus while carrying (motivates urgency)
        speed_frac = speed / max(max_speed, 1e-6)
        reward += 0.1 * speed_frac

        # Proximity bonus: graduated reward for being close to home
        home_proximity = max(0.0, 1.0 - dist_to_home / (0.5 * field_diag))
        reward += 0.05 * home_proximity

    else:
        # ── Not carrying: close the gap to the enemy flag ────────────────────
        dist_to_flag      = _safe_distance(pos, enemy_flag_pos)
        prev_dist_to_flag = _safe_distance(prev_pos, enemy_flag_pos)
        approach          = prev_dist_to_flag - dist_to_flag
        reward += 0.20 * approach

        # Speed bonus while attacking (motivates committing to runs)
        if not on_own_side:
            speed_frac = speed / max(max_speed, 1e-6)
            reward += 0.04 * speed_frac

        # ── Scrimmage-crossing bonus (reward committing to enemy territory) ──
        prev_on_own = True if prev_state is None else bool(prev_state["agent_on_sides"][agent_idx])
        just_crossed = prev_on_own and not on_own_side
        if just_crossed:
            reward += 0.20

        # ── Territory presence reward ─────────────────────────────────────────
        # Graduated: the deeper into enemy half, the bigger the reward.
        if not on_own_side:
            dist_past_scrim = _safe_distance(pos, scrim_mid)
            depth_frac      = min(dist_past_scrim / (0.5 * field_diag), 1.0)
            reward += 0.02 + 0.04 * depth_frac   # up to +0.06/step deep in enemy half

        # ── Flag proximity bonus ──────────────────────────────────────────────
        # Graduated bonus for being close to the enemy flag without yet grabbing.
        if not on_own_side:
            flag_proximity = max(0.0, 1.0 - dist_to_flag / (0.4 * field_diag))
            reward += 0.04 * flag_proximity

    # ──────────────────────────────────────────────────────────────────────────
    # 6. DANGER AWARENESS — untagged defender nearby while on enemy side
    # ──────────────────────────────────────────────────────────────────────────
    DANGER_RADIUS = 3.0 * catch_radius
    if not on_own_side and not has_flag:
        for opp_agent_idx in opp_agent_inds:
            opp_pos    = _safe_array(state["agent_position"][opp_agent_idx])
            opp_tagged = bool(state["agent_is_tagged"][opp_agent_idx])
            dist       = _safe_distance(pos, opp_pos)
            if not opp_tagged and dist < DANGER_RADIUS:
                # Penalty scales with closeness
                reward -= 0.15 * (1.0 - dist / DANGER_RADIUS)

    # ──────────────────────────────────────────────────────────────────────────
    # 7. CARRYING DANGER — extra urgency while carrying flag near enemy
    # ──────────────────────────────────────────────────────────────────────────
    # When carrying, being close to an untagged enemy on their side is very dangerous.
    CARRY_DANGER_RADIUS = 4.0 * catch_radius
    if has_flag:
        for opp_agent_idx in opp_agent_inds:
            opp_pos    = _safe_array(state["agent_position"][opp_agent_idx])
            opp_tagged = bool(state["agent_is_tagged"][opp_agent_idx])
            dist       = _safe_distance(pos, opp_pos)
            if not opp_tagged and dist < CARRY_DANGER_RADIUS:
                reward -= 0.25 * (1.0 - dist / CARRY_DANGER_RADIUS)

    # ──────────────────────────────────────────────────────────────────────────
    # 8. OPPORTUNISTIC TAG BONUS
    # ──────────────────────────────────────────────────────────────────────────
    if state["agent_made_tag"][agent_idx] is not None:
        tagged_idx     = state["agent_made_tag"][agent_idx]
        tagged_had_flag = bool(prev_state["agent_has_flag"][tagged_idx]) if prev_state else False
        reward += 0.30
        if tagged_had_flag:
            reward += 0.50   # extra bonus for stripping the flag from a carrier

    return float(reward)

# ──────────────────────────────────────────────────────────────────────────────
# Defensive reward
# ──────────────────────────────────────────────────────────────────────────────

def _patrol_score(pos: np.ndarray, own_home: np.ndarray,
                  scrim_mid: np.ndarray, env_diag: float) -> float:
    """
    Returns [0, 1] quality-of-position score for the defence corridor.
    Score peaks at the midpoint between own flag and scrimmage line
    (the ideal patrol corridor) and falls off smoothly in all directions.
    """
    corridor_center  = (own_home + scrim_mid) * 0.5
    dist_to_corridor = _safe_distance(pos, corridor_center)
    return max(0.0, 1.0 - dist_to_corridor / (0.5 * env_diag))
 
 
# ──────────────────────────────────────────────────────────────────────────────
# Defensive reward
# ──────────────────────────────────────────────────────────────────────────────
 
def defensive_reward(
    agent_id, team, agents, agent_inds_of_team, state, prev_state,
    env_size, agent_radius, catch_radius, scrimmage_coords, max_speeds, tagging_cooldown,
) -> float:
    """
    Optimised for the flag-guardian / defender role.
 
    Reward calibration summary
    ──────────────────────────
    Event                                    Reward
    ─────────────────────────────────────    ──────
    Per-step: patrol corridor (max)          +0.06
    Per-step: flag safe at home              +0.10
    Tag any enemy on own side                +2.50
    Strip tag (tagged the flag carrier)      +5.50  (2.50 + 3.00 bonus)
    Team-level tag credit                    +0.40 per tag
    ─────────────────────────────────────    ──────
    Own flag grabbed (event)                 -1.50  (base also gives -0.25)
    Own flag grabbed (per-step drain)        -0.08
    Own flag captured (event)                -4.00  (base also gives -1.00)
    Getting tagged (event)                   -1.50 / -3.00 if flag already out
    OOB (event)                              -1.50
    Loitering (sustained)                    up to -0.60/step
    Spinning in place                        up to -0.80/step
    Idle (single step, no movement)          -0.10
    ─────────────────────────────────────    ──────
    Offset check:
      flag grabbed (-1.50) + strip tag (+3.00) = net +1.50  → strong recovery incentive
      flag captured (-4.00) requires 2 tags to fully recover → catastrophic to let through
    """
    agent_idx  = agents.index(agent_id)
    team_idx   = _team_index(team)
    opp_team   = _opponent_team(team)
    opp_idx    = _team_index(opp_team)
    max_speed  = float(max_speeds[agent_idx])
 
    # ── State unpacking ────────────────────────────────────────────────────────
    pos            = _safe_array(state["agent_position"][agent_idx])
    prev_pos       = pos if prev_state is None else _safe_array(prev_state["agent_position"][agent_idx])
    speed          = float(state["agent_speed"][agent_idx])
    heading        = float(state["agent_heading"][agent_idx])
 
    has_flag       = bool(state["agent_has_flag"][agent_idx])
    prev_has_flag  = False if prev_state is None else bool(prev_state["agent_has_flag"][agent_idx])
 
    is_tagged      = bool(state["agent_is_tagged"][agent_idx])
    prev_is_tagged = False if prev_state is None else bool(prev_state["agent_is_tagged"][agent_idx])
 
    is_oob         = bool(state["agent_oob"][agent_idx])
    prev_is_oob    = False if prev_state is None else bool(prev_state["agent_oob"][agent_idx])
    is_on_own_side = bool(state["agent_on_sides"][agent_idx])
 
    own_home       = _safe_array(state["flag_home"][team_idx])
    own_flag_pos   = _safe_array(state["flag_position"][team_idx])  # moves when taken
 
    our_flag_taken      = bool(state["flag_taken"][team_idx])
    prev_our_flag_taken = False if prev_state is None else bool(prev_state["flag_taken"][team_idx])
    opp_flag_taken      = bool(state["flag_taken"][opp_idx])
 
    opp_agent_inds = agent_inds_of_team[opp_team]
    env_diag       = float(np.linalg.norm(_safe_array(env_size)))
    scrim_mid      = (_safe_array(scrimmage_coords[0]) + _safe_array(scrimmage_coords[1])) * 0.5
 
    # ── Sparse base ───────────────────────────────────────────────────────────
    reward = _base_sparse_reward(agent_id, team, agents, state, prev_state)
 
    # ──────────────────────────────────────────────────────────────────────────
    # 1. HARD PENALTIES — tagged or OOB
    #    Getting tagged as a defender is doubly bad when the flag is already out,
    #    because it leaves zero cover near the home.
    # ──────────────────────────────────────────────────────────────────────────
 
    just_got_tagged = is_tagged and not prev_is_tagged
    if just_got_tagged:
        exposure_mult = 2.0 if our_flag_taken else 1.0
        reward -= 1.50 * exposure_mult          # -1.50 normally, -3.00 when flag is out
        if prev_has_flag:
            reward -= 1.00                       # also dropped the flag
 
    just_oob = is_oob and not prev_is_oob
    if just_oob:
        reward -= 1.50
        if prev_has_flag:
            reward -= 1.00
 
    if is_tagged:
        reward -= 0.90                           # per-step drain while walking home
        _loiter_history.pop(agent_id, None)
        _heading_history.pop(agent_id, None)
        return float(reward)
 
    if is_oob:
        reward -= 1.50
        _loiter_history.pop(agent_id, None)
        _heading_history.pop(agent_id, None)
        return float(reward)
    
    if not is_on_own_side:                       # useless to be on the enemy side as a defender 
        reward -= 0.8                           # small per-step drain when off own side (can't tag from here)
        return float(reward)                     # no further incentives off own side — just encourage retreat
 
    # ──────────────────────────────────────────────────────────────────────────
    # 2. OWN FLAG EVENTS
    #    grab malus   → -1.50 one-shot  + -0.08/step drain
    #    capture malus → -4.00 one-shot  (on top of base -1.00)
    #
    #    Offset design:
    #      strip tag bonus is +3.00 on top of the +2.50 base tag = +5.50 total.
    #      That gives net +5.50 - 1.50 = +4.00 for recovering the flag, which
    #      is enough to wipe the grab malus and still reward the defender.
    #      If the flag is captured anyway, -4.00 requires two more tags to
    #      offset — making a capture a genuinely catastrophic outcome.
    # ──────────────────────────────────────────────────────────────────────────
 
    just_flag_grabbed = our_flag_taken and not prev_our_flag_taken
    if just_flag_grabbed:
        reward -= 1.50                           # one-shot event penalty
 
    opp_cap_delta = _counter_delta(state, prev_state, "captures", opp_idx)
    if opp_cap_delta > 0:
        reward -= 4.00 * opp_cap_delta           # catastrophic, on top of base -1.00
 
    if our_flag_taken:
        reward -= 0.08                           # per-step urgency drain
    else:
        reward += 0.10                           # per-step "flag is safe" bonus
 
    # Small morale boost when a teammate is carrying the enemy flag
    if opp_flag_taken:
        reward += 0.05
        
    # ──────────────────────────────────────────────────────────────────────────
    # 3. TAGGING REWARDS
    #    Base tag:   +2.50
    #    Strip tag:  +3.00 extra when the tagged enemy had the flag
    #    Team credit: +0.40 per team tag (encourages coordinated pincer)
    # ──────────────────────────────────────────────────────────────────────────
 
    if state["agent_made_tag"][agent_idx] is not None:
        tagged_idx      = state["agent_made_tag"][agent_idx]
        tagged_had_flag = bool(prev_state["agent_has_flag"][tagged_idx]) if prev_state else False
        reward += 2.50
        if tagged_had_flag:
            reward += 3.00   # strip tag — directly offsets the grab malus and more
 
    tag_delta = _counter_delta(state, prev_state, "tags", team_idx)
    if tag_delta > 0:
        reward += 0.40 * tag_delta
 
    # ──────────────────────────────────────────────────────────────────────────
    # 4. LOITERING & SPINNING
    #    Exception: give a pass when standing directly on the flag home
    #    (a stationary guard right on the flag is a legitimate strategy).
    # ──────────────────────────────────────────────────────────────────────────
 
    guarding_flag = _safe_distance(pos, own_home) < 1.5 * catch_radius
 
    if not guarding_flag:
        loiter_penalty = _detect_loiter(agent_id, pos,speed)
        if loiter_penalty > 0:
            reward -= 0.60 * loiter_penalty      # up to -0.60/step
 
        spin_penalty = _detect_spin(agent_id, heading, speed)
        if spin_penalty > 0:
            reward -= 0.80 * spin_penalty        # up to -0.80/step
 
        step_dist = _safe_distance(pos, prev_pos)
        if step_dist < 0.01:
            reward -= 0.10                       # flat dead-stop penalty
 
    # ──────────────────────────────────────────────────────────────────────────
    # 5. PATROL REWARD — active movement through the defence corridor
    #    Rewards the agent for occupying the zone between the flag and the
    #    scrimmage line.  When a threat is active (section 6), both rewards
    #    can fire — patrol keeps the agent moving, threat-tracking points
    #    them at the right target.
    # ──────────────────────────────────────────────────────────────────────────
 
    if is_on_own_side:
        patrol = _patrol_score(pos, own_home, scrim_mid, env_diag)
        reward += 0.06 * patrol                  # up to +0.06/step at corridor centre
 
        # Extra reward for actively moving forward when no flag crisis
        if not our_flag_taken and prev_state is not None:
            forward_progress = _safe_distance(prev_pos, scrim_mid) - _safe_distance(pos, scrim_mid)
            reward += 0.05 * max(forward_progress, 0.0)
 
    else:
        # Off own side: small nudge back (can't tag from here)
        retreat_progress = _safe_distance(prev_pos, scrim_mid) - _safe_distance(pos, scrim_mid)
        reward += 0.04 * max(-retreat_progress, 0.0)  # reward moving back toward own side
 
    # ──────────────────────────────────────────────────────────────────────────
    # 6. THREAT DETECTION & RESPONSE
    #    For each untagged enemy on OUR side:
    #      a) Reward closing distance (intercept progress)
    #      b) Proximity bonus when in tag range
    #      c) Idle penalty when enemy is near flag but we're far
    #    Urgency doubles when the enemy is the flag carrier.
    # ──────────────────────────────────────────────────────────────────────────
 
    THREAT_RADIUS    = 5.0 * catch_radius
    INTERCEPT_RADIUS = 3.0 * catch_radius
 
    nearest_threat_dist = float("inf")
    num_threats         = 0
 
    for opp_agent_idx in opp_agent_inds:
        opp_pos         = _safe_array(state["agent_position"][opp_agent_idx])
        opp_tagged      = bool(state["agent_is_tagged"][opp_agent_idx])
        opp_on_own_side = bool(state["agent_on_sides"][opp_agent_idx])  # enemy's own half
        opp_has_flag    = bool(state["agent_has_flag"][opp_agent_idx])
 
        if opp_tagged or opp_on_own_side:
            continue
 
        num_threats += 1
        dist_to_opp      = _safe_distance(pos, opp_pos)
        dist_opp_to_flag = _safe_distance(opp_pos, own_home)
 
        if dist_to_opp < nearest_threat_dist:
            nearest_threat_dist = dist_to_opp
 
        # Carrier is twice as urgent to intercept
        urgency_mult = 2.0 if opp_has_flag else 1.0
 
        # a) Intercept progress
        if prev_state is not None:
            prev_dist_to_opp   = _safe_distance(prev_pos, opp_pos)
            intercept_progress = prev_dist_to_opp - dist_to_opp
            reward += urgency_mult * 0.20 * intercept_progress
 
        # b) Proximity bonus: close enough to tag next step
        if dist_to_opp < INTERCEPT_RADIUS:
            reward += urgency_mult * 0.25 * (1.0 - dist_to_opp / INTERCEPT_RADIUS)
 
        # c) Idle penalty: enemy near flag, we're far away
        if dist_opp_to_flag < THREAT_RADIUS and dist_to_opp > THREAT_RADIUS:
            threat_factor = 1.0 - dist_opp_to_flag / THREAT_RADIUS
            idle_factor   = min(1.0, dist_to_opp / env_diag)
            reward -= urgency_mult * 0.12 * threat_factor * idle_factor
 
    # ──────────────────────────────────────────────────────────────────────────
    # 7. FLAG-CHASE MODE — when our flag is in the field, chase the carrier
    #    This overrides the normal patrol shaping (section 5) and gives a
    #    stronger signal to pursue the actual flag position.
    # ──────────────────────────────────────────────────────────────────────────
 
    if our_flag_taken and prev_state is not None:
        progress_to_flag = (
            _safe_distance(prev_pos, own_flag_pos)
            - _safe_distance(pos, own_flag_pos)
        )
        reward += 0.30 * progress_to_flag        # stronger pull than normal intercept
 
        # Speed bonus: urgency to catch the carrier
        speed_frac = speed / max(max_speed, 1e-6)
        reward += 0.06 * speed_frac
 
    # ──────────────────────────────────────────────────────────────────────────
    # 8. POSITIONAL AWARENESS — zone-based shaping when idle & no threat
    #    When there are no active threats, reward the agent for staying in
    #    the optimal intercept position (halfway between flag and scrimmage).
    #    This gives the agent a resting posture between engagements.
    # ──────────────────────────────────────────────────────────────────────────
 
    if num_threats == 0 and not our_flag_taken:
        ideal_pos  = (own_home + scrim_mid) * 0.5
        dist_ideal = _safe_distance(pos, ideal_pos)
        # Proximity to ideal: 1.0 at ideal, 0.0 at field edge
        ideal_score = max(0.0, 1.0 - dist_ideal / (0.4 * env_diag))
        reward += 0.04 * ideal_score
 
    return float(reward)


# ──────────────────────────────────────────────────────────────────────────────
# Balanced and mixed
# ──────────────────────────────────────────────────────────────────────────────

def balanced_reward(
    agent_id, team, agents, agent_inds_of_team, state, prev_state,
    env_size, agent_radius, catch_radius, scrimmage_coords, max_speeds, tagging_cooldown,
) -> float:
    kw = dict(
        agent_id=agent_id, team=team, agents=agents,
        agent_inds_of_team=agent_inds_of_team, state=state, prev_state=prev_state,
        env_size=env_size, agent_radius=agent_radius, catch_radius=catch_radius,
        scrimmage_coords=scrimmage_coords, max_speeds=max_speeds,
        tagging_cooldown=tagging_cooldown,
    )
    sparse = _base_sparse_reward(agent_id, team, agents, state, prev_state)
    attack = aggressive_reward(**kw) - sparse
    defend = defensive_reward(**kw) - sparse
    return float(sparse + 0.6 * attack + 0.4 * defend)


def mixed_reward(
    agent_id, team, agents, agent_inds_of_team, state, prev_state,
    env_size, agent_radius, catch_radius, scrimmage_coords, max_speeds, tagging_cooldown,
) -> float:
    """
    Mixed reward: aggressive for even-indexed agents, defensive for odd-indexed.
    Works for any team size.
    """
    kw = dict(
        agent_id=agent_id, team=team, agents=agents,
        agent_inds_of_team=agent_inds_of_team, state=state, prev_state=prev_state,
        env_size=env_size, agent_radius=agent_radius, catch_radius=catch_radius,
        scrimmage_coords=scrimmage_coords, max_speeds=max_speeds,
        tagging_cooldown=tagging_cooldown,
    )
    if agents.index(agent_id) % 2 == 0:
        return aggressive_reward(**kw)
    else:
        return defensive_reward(**kw)


def build_reward_config(reward_mode: str,
                        blue_agents: list[str],
                        red_agents:  list[str]) -> dict:
    """
    Build reward config keyed by agent ID.
    Blue agents get the chosen reward function; red agents get None.
    Works for any team size.
    """

    
    reward_map = {
        "baseline":   rew.caps_and_grabs,
        "aggressive": aggressive_reward,
        "defensive":  defensive_reward,
        "balanced":   balanced_reward,
        "mixed":      mixed_reward,
    }
    fn = reward_map[reward_mode]
    return {**{aid: fn   for aid in blue_agents},
            **{aid: None for aid in red_agents}}


# ─────────────────────────────────────────────────────────────────────────────
#  Neural Networks
# ─────────────────────────────────────────────────────────────────────────────

def _ortho(layer: nn.Linear, gain: float = np.sqrt(2)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def _make_mlp(in_dim: int, out_dim: int, hidden: int,
              out_gain: float = 0.01) -> nn.Sequential:
    return nn.Sequential(
        _ortho(nn.Linear(in_dim, hidden)), nn.Tanh(),
        _ortho(nn.Linear(hidden, hidden)), nn.Tanh(),
        _ortho(nn.Linear(hidden, out_dim), gain=out_gain),
    )


class Actor(nn.Module):
    """Decentralized policy  pi_theta(a | o_i)  -->  logits (ACT_DIM,).
    Input dimension is always OBS_DIM regardless of team size."""
    def __init__(self,OBS_DIM):
        super().__init__()
        self.net = _make_mlp(OBS_DIM, ACT_DIM, HIDDEN_SIZE, out_gain=0.01)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def dist(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.forward(obs))

    @torch.no_grad()
    def act(self, obs: torch.Tensor):
        d = self.dist(obs)
        a = d.sample()
        return a, d.log_prob(a), d.entropy()

    @torch.no_grad()
    def act_greedy(self, obs: torch.Tensor):
        d = self.dist(obs)
        a = torch.argmax(d.logits, dim=-1)
        return a


class CentralizedActor(nn.Module):
    """Centralized policy  pi_theta(a | o_0 || ... || o_{N-1})  -->  logits (ACT_DIM,).
    global_obs_dim = OBS_DIM * N, so this must be instantiated with
    the correct team size."""
    def __init__(self, n_blue: int,OBS_DIM: int):
        super().__init__()
        global_obs_dim = OBS_DIM * n_blue
        self.net = _make_mlp(global_obs_dim, ACT_DIM, HIDDEN_SIZE*n_blue, out_gain=0.01)

    def forward(self, global_obs: torch.Tensor) -> torch.Tensor:
        return self.net(global_obs)

    def dist(self, global_obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.forward(global_obs))


class Critic(nn.Module):
    """Centralized value  V_phi(o_0 || ... || o_{N-1})  -->  scalar.
    global_obs_dim = OBS_DIM * N, so this must be instantiated with
    the correct team size."""
    def __init__(self, n_blue: int,OBS_DIM: int):
        super().__init__()
        global_obs_dim = OBS_DIM * n_blue
        self.net = _make_mlp(global_obs_dim, 1, HIDDEN_SIZE*n_blue, out_gain=1.0)

    def forward(self, global_obs: torch.Tensor) -> torch.Tensor:
        return self.net(global_obs).squeeze(-1)   # (B,)

# ─────────────────────────────────────────────────────────────────────────────
#  Rollout Buffer
# ─────────────────────────────────────────────────────────────────────────────

class RolloutBuffer:
    """
    Stores ROLLOUT_LEN steps x n_blue agents.
    n_blue and global_obs_dim are set at construction time,
    so the buffer works for any team size.
    """
    def __init__(self, n_blue: int, OBS_DIM: int):
        global ROLLOUT_LEN
        self.n_blue         = n_blue
        self.OBS_DIM        = OBS_DIM
        self.global_obs_dim = OBS_DIM * n_blue
        T, N, G = ROLLOUT_LEN, n_blue, self.global_obs_dim

        self.obs        = np.zeros((T, N, OBS_DIM), dtype=np.float32)
        self.global_obs = np.zeros((T, G),          dtype=np.float32)
        self.actions    = np.zeros((T, N),           dtype=np.int64)
        self.log_probs  = np.zeros((T, N),           dtype=np.float32)
        self.rewards    = np.zeros((T, N),           dtype=np.float32)
        self.values     = np.zeros((T, N),           dtype=np.float32)
        self.dones      = np.zeros((T, N),           dtype=np.float32)
        self.ptr        = 0

    def add(self, obs, global_obs, actions, log_probs, rewards, values, dones):
        t = self.ptr
        self.obs[t]        = obs           # (N, OBS_DIM)
        self.global_obs[t] = global_obs    # (G,)
        self.actions[t]    = actions       # (N,)
        self.log_probs[t]  = log_probs     # (N,)
        self.rewards[t]    = rewards       # (N,)
        self.values[t]     = values        # (N,)
        self.dones[t]      = dones         # (N,)
        self.ptr += 1

    def full(self) -> bool:
        return self.ptr >= ROLLOUT_LEN

    def reset(self):
        self.ptr = 0

    def compute_gae(self, last_values: np.ndarray,
                    last_dones: np.ndarray):
        """GAE advantage estimation. Returns advantages (T, N) and returns (T, N)."""
        advantages = np.zeros_like(self.rewards)
        gae        = np.zeros(self.n_blue, dtype=np.float32)

        for t in reversed(range(ROLLOUT_LEN)):
            if t == ROLLOUT_LEN - 1:
                nv = last_values
                nd = 1.0 - last_dones
            else:
                nv = self.values[t + 1]
                nd = 1.0 - self.dones[t + 1]

            delta         = self.rewards[t] + GAMMA * nv * nd - self.values[t]
            gae           = delta + GAMMA * GAE_LAMBDA * nd * gae
            advantages[t] = gae

        return advantages, advantages + self.values

    def get_flat_tensors(self, advantages: np.ndarray, returns: np.ndarray) -> dict:
        """
        Flatten (T, N, ...) --> (T*N, ...) and move to DEVICE.
        global_obs is replicated per-agent so every sample carries the full
        team observation for the centralized critic.
        """
        TN       = ROLLOUT_LEN * self.n_blue
        adv_flat = advantages.flatten()
        adv_norm = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        def to_t(arr):
            return torch.from_numpy(arr.reshape(TN, *arr.shape[2:])).to(DEVICE)

        # (T, G) --> (T, N, G) --> (T*N, G)
        global_rep = np.repeat(self.global_obs[:, np.newaxis, :], self.n_blue, axis=1)

        return dict(
            obs        = to_t(self.obs),
            global_obs = to_t(global_rep),
            actions    = to_t(self.actions),
            log_probs  = to_t(self.log_probs),
            advantages = torch.from_numpy(adv_norm.astype(np.float32)).to(DEVICE),
            returns    = to_t(returns),
            # per-sample agent index in [0, n_blue) for routing to the right actor
            agent_ids  = (torch.arange(self.n_blue, device=DEVICE)
                               .unsqueeze(0).expand(ROLLOUT_LEN, -1)
                               .reshape(-1)),
        )


# ─────────────────────────────────────────────────────────────────────────────
#  MAPPO Trainer
# ─────────────────────────────────────────────────────────────────────────────

class MAPPO:
    """
    MAPPO trainer.

    Parameters
    ----------
    blue_agents   : list of agent IDs to train  (e.g. ["agent_0", "agent_1"])
    shared_policy : share one Actor across all blue agents when True
    """

    def __init__(self, blue_agents: list[str],OBS_DIM: int, shared_policy: bool = False):
        self.blue_agents   = blue_agents
        self.n_blue        = len(blue_agents)
        self.OBS_DIM       = OBS_DIM
        self.shared_policy = shared_policy
        self.update_count  = 0

        # ── Actors ────────────────────────────────────────────────────────
        if shared_policy:
            _shared = Actor(OBS_DIM).to(DEVICE)
            self.actors = {aid: _shared for aid in blue_agents}
        else:
            self.actors = {aid: Actor(OBS_DIM).to(DEVICE) for aid in blue_agents}

        # Critic input size scales with team size
        self.critic = Critic(n_blue=self.n_blue, OBS_DIM=self.OBS_DIM).to(DEVICE)

        # ── Optimizers ────────────────────────────────────────────────────
        unique_actors = list({id(a): a for a in self.actors.values()}.values())
        actor_params  = [p for a in unique_actors for p in a.parameters()]
        self.actor_opt  = optim.Adam(actor_params,             lr=LR_ACTOR,  eps=1e-5)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=LR_CRITIC, eps=1e-5)

        # ── Buffer ────────────────────────────────────────────────────────
        self.buffer = RolloutBuffer(n_blue=self.n_blue, OBS_DIM=self.OBS_DIM)

    # ── Inference ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def select_actions(self, obs_dict: dict) -> tuple:
        """
        obs_dict : {agent_id: np.ndarray(OBS_DIM,)} for all blue agents.

        Returns
          actions_dict  : {agent_id: int}
          log_probs_arr : np.ndarray (n_blue,)
          values        : np.ndarray (n_blue,)  -- same value (shared critic)
          obs_arr       : np.ndarray (n_blue, OBS_DIM)
          global_obs    : np.ndarray (n_blue * OBS_DIM,)
        """
        obs_list   = [obs_dict.get(i, np.zeros(self.OBS_DIM, dtype=np.float32))
                      for i in self.blue_agents]
        obs_arr    = np.stack(obs_list)           # (N, OBS_DIM)
        global_obs = obs_arr.flatten()            # (N * OBS_DIM,)
        global_t   = (torch.from_numpy(global_obs)
                          .float().to(DEVICE).unsqueeze(0))  # (1, G)

        actions_dict  = {}
        log_probs_arr = np.zeros(self.n_blue, dtype=np.float32)

        for i, aid in enumerate(self.blue_agents):
            self.actors[aid].eval()
            obs_t = (torch.from_numpy(obs_list[i])
                         .float().to(DEVICE).unsqueeze(0))
            a, lp, _ = self.actors[aid].act(obs_t)
            actions_dict[aid]  = a.item()
            log_probs_arr[i]   = lp.item()

        self.critic.eval()
        val    = self.critic(global_t).item()
        values = np.full(self.n_blue, val, dtype=np.float32)

        return actions_dict, log_probs_arr, values, obs_arr, global_obs

    # ── Buffer population ──────────────────────────────────────────────────

    def store(self, obs_arr, global_obs, actions_dict, log_probs,
              rewards_dict, values, dones_dict):
        rewards = np.array([rewards_dict.get(a, 0.0)    for a in self.blue_agents], dtype=np.float32)
        dones   = np.array([float(dones_dict.get(a, False)) for a in self.blue_agents], dtype=np.float32)
        actions = np.array([actions_dict[a]              for a in self.blue_agents], dtype=np.int64)
        self.buffer.add(obs_arr, global_obs, actions, log_probs, rewards, values, dones)

    # ── PPO Update ─────────────────────────────────────────────────────────

    def update(self, last_obs_dict: dict, last_dones_dict: dict) -> dict:
        """Compute GAE and run N_EPOCHS PPO passes. Returns loss scalars."""

        last_obs  = np.stack([last_obs_dict.get(a, np.zeros(self.OBS_DIM, dtype=np.float32))
                               for a in self.blue_agents])
        last_glob = last_obs.flatten()
        with torch.no_grad():
            self.critic.eval()
            last_val = self.critic(
                torch.from_numpy(last_glob).float().to(DEVICE).unsqueeze(0)
            ).item()

        last_values = np.full(self.n_blue, last_val, dtype=np.float32)
        last_dones  = np.array([float(last_dones_dict.get(a, False))
                                 for a in self.blue_agents], dtype=np.float32)

        advantages, returns = self.buffer.compute_gae(last_values, last_dones)
        data = self.buffer.get_flat_tensors(advantages, returns)
        self.buffer.reset()

        TN      = ROLLOUT_LEN * self.n_blue
        indices = np.arange(TN)

        pg_losses, v_losses, ent_losses, clip_fracs = [], [], [], []

        for a in set(self.actors.values()):
            a.train()
        self.critic.train()

        for _ in range(N_EPOCHS):
            np.random.shuffle(indices)
            for start in range(0, TN, MINIBATCH_SIZE):
                mb = indices[start: start + MINIBATCH_SIZE]
                if len(mb) < 2:
                    continue

                mb_obs    = data["obs"][mb]
                mb_gobs   = data["global_obs"][mb]
                mb_acts   = data["actions"][mb]
                mb_old_lp = data["log_probs"][mb]
                mb_adv    = data["advantages"][mb]
                mb_ret    = data["returns"][mb]
                mb_aids   = data["agent_ids"][mb]

                # ── New log-probs & entropy ───────────────────────────
                new_lp  = torch.zeros(len(mb), device=DEVICE)
                entropy = torch.zeros(len(mb), device=DEVICE)

                if self.shared_policy:
                    # Single actor: all samples in one forward pass
                    d       = self.actors[self.blue_agents[0]].dist(mb_obs)
                    new_lp  = d.log_prob(mb_acts)
                    entropy = d.entropy()
                else:
                    for i, aid in enumerate(self.blue_agents):
                        mask = mb_aids == i
                        if not mask.any():
                            continue
                        d             = self.actors[aid].dist(mb_obs[mask])
                        new_lp[mask]  = d.log_prob(mb_acts[mask])
                        entropy[mask] = d.entropy()

                # ── Clipped surrogate objective ───────────────────────
                ratio   = torch.exp(new_lp - mb_old_lp)
                pg_loss = -torch.min(
                    ratio * mb_adv,
                    torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * mb_adv,
                ).mean()

                # ── Centralized value loss ────────────────────────────
                v_loss = 0.5 * ((self.critic(mb_gobs) - mb_ret) ** 2).mean()

                # ── Combined loss ─────────────────────────────────────
                loss = pg_loss + VF_COEF * v_loss - ENT_COEF * entropy.mean()

                self.actor_opt.zero_grad()
                self.critic_opt.zero_grad()
                loss.backward()

                nn.utils.clip_grad_norm_(
                    [p for a in set(self.actors.values()) for p in a.parameters()],
                    MAX_GRAD_NORM,
                )
                nn.utils.clip_grad_norm_(self.critic.parameters(), MAX_GRAD_NORM)

                self.actor_opt.step()
                self.critic_opt.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                ent_losses.append(entropy.mean().item())
                clip_fracs.append(((ratio - 1).abs() > CLIP_EPS).float().mean().item())

        self.update_count += 1
        return dict(
            pg_loss   = float(np.mean(pg_losses)),
            v_loss    = float(np.mean(v_losses)),
            entropy   = float(np.mean(ent_losses)),
            clip_frac = float(np.mean(clip_fracs)),
        )
        
    def change_buffer_size(self, new_size: int):
        """Change the rollout buffer size at runtime (e.g. for curriculum learning)."""
        global ROLLOUT_LEN
        ROLLOUT_LEN = new_size
        self.buffer = RolloutBuffer(n_blue=self.n_blue, OBS_DIM=self.OBS_DIM)

    # ── Checkpoint helpers ─────────────────────────────────────────────────

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "critic":        self.critic.state_dict(),
            "actor_opt":     self.actor_opt.state_dict(),
            "critic_opt":    self.critic_opt.state_dict(),
            "update_count":  self.update_count,
            "shared_policy": self.shared_policy,
            "n_blue":        self.n_blue,
            "blue_agents":   self.blue_agents,
        }
        seen = set()
        for aid, actor in self.actors.items():
            if id(actor) not in seen:
                payload[f"actor_{aid}"] = actor.state_dict()
                seen.add(id(actor))
        torch.save(payload, path)
        print(f"Checkpoint saved : {path}")

    def load(self, path: str):
        if not os.path.exists(path):
            print(f"Checkpoint not found: {path}")
            return
        payload = torch.load(path, map_location=DEVICE)
        # Validate that the checkpoint matches the current team size
        ckpt_n = payload.get("n_blue")
        if ckpt_n is not None and ckpt_n != self.n_blue:
            raise ValueError(
                f"Checkpoint has n_blue={ckpt_n} but current MAPPO has "
                f"n_blue={self.n_blue}. Re-run with --team-size {ckpt_n}."
            )
        self.critic.load_state_dict(payload["critic"])
        self.actor_opt.load_state_dict(payload["actor_opt"])
        self.critic_opt.load_state_dict(payload["critic_opt"])
        self.update_count = payload.get("update_count", 0)
        seen = set()
        for aid, actor in self.actors.items():
            key = f"actor_{aid}"
            if key in payload and id(actor) not in seen:
                actor.load_state_dict(payload[key])
                seen.add(id(actor))
        print(f"Checkpoint loaded : {path}  (n_blue={self.n_blue})")

    @torch.no_grad()
    def act(self, obs_dict: dict) -> dict:
        """Deterministic (argmax) action selection for evaluation / rendering."""
        actions = {}
        tmp = self.blue_agents[0]
        for aid in self.blue_agents:
            # self.actors[aid].eval()
            self.actors[tmp].eval()
            obs_t = (torch.from_numpy(
                obs_dict.get(aid, np.zeros(self.OBS_DIM, dtype=np.float32))
            ).float().to(DEVICE).unsqueeze(0))
            # actions[aid] = self.actors[aid](obs_t).argmax(dim=-1).item()
            actions[aid] = self.actors[tmp](obs_t).argmax(dim=-1).item()
        return actions


# ─────────────────────────────────────────────────────────────────────────────
#  Random opponent policy  (mirrors RandPolicy from the PPO baseline)
# ─────────────────────────────────────────────────────────────────────────────

class RandomOpponent:
    """Uniformly random policy for the red team -- no learning."""
    def __init__(self, action_spaces: dict, red_agents: list[str]):
        self.action_spaces = action_spaces
        self.red_agents    = red_agents

    def act(self, obs_dict: dict) -> dict:
        return {aid: self.action_spaces[aid].sample()
                for aid in obs_dict if aid in self.red_agents}
        
        
class HeuristicOpponent:
    """Heuristic policy for the red team -- no learning."""
    def __init__(self, action_spaces: dict, red_agents: list[str],env ):
        self.action_spaces = action_spaces
        self.red_agents    = {a: Heuristic_CTF_Agent(a, env, mode="hard", continuous=False) for a in red_agents}



    def act(self, obs, info) -> dict:
        computed_actions = [ag.compute_action(obs, info) for ag in self.red_agents.values()]
        # actions = { f'agent_{i}' : computed_actions[i] for i in range(len(computed_actions))}
        actions = { aid: computed_actions[i] for i, aid in enumerate(self.red_agents)}
        return actions
        
# ─────────────────────────────────────────────────────────────────────────────
#  Environment factory
# ─────────────────────────────────────────────────────────────────────────────

def make_env(args, reward_config: dict, normalized = False):
    cfg = config_dict_std.copy()
    if normalized:
        cfg = {**config_dict_std, "normalize_obs": True, "normalize_state": True}

    cfg["sim_speedup_factor"] = args.sim_speedup
    cfg["max_score"]          = args.max_score
    cfg["max_time"]           = args.max_time
    cfg["tagging_cooldown"]   = args.tagging_cooldown
    cfg["tag_on_oob"]         = True

    return pyquaticus_v0.PyQuaticusEnv(
        config_dict   = cfg,
        render_mode   = "human" if args.render else None,
        reward_config = reward_config,
        team_size     = args.team_size,   # <-- dynamic
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Training loop
# ─────────────────────────────────────────────────────────────────────────────

def get_dims(team_size: int) -> int:
    if team_size ==1:
        OBS_DIM=29
    if team_size ==2:
        OBS_DIM=45
    if team_size ==3:
        OBS_DIM=61
    if team_size ==4:
        OBS_DIM=77
    return OBS_DIM

def train(args):
    rewards_tab=[]
    pg_losses=[]
    v_losses=[]
    entropies=[]
    clip_fracs=[]

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    global OBS_DIM
    global ROLLOUT_LEN
    OBS_DIM = get_dims(args.team_size)
    # print(f"Computed OBS_DIM={OBS_DIM} for team_size={args.team_size}")

    # Derive agent lists from team size
    blue_agents, red_agents = make_agent_lists(args.team_size)

    reward_config = build_reward_config(args.reward_mode, blue_agents, red_agents)
    env           = make_env(args, reward_config)
    
    red_policy    = RandomOpponent(env.action_spaces, red_agents)
    # red_policy    = HeuristicOpponent(env.action_spaces, red_agents,env)
    mappo         = MAPPO(blue_agents=blue_agents, shared_policy=args.shared_policy, OBS_DIM=OBS_DIM)

    save_root = os.path.join(".", "mappo_checkpoints")
    os.makedirs(save_root, exist_ok=True)

    ep_rewards        = defaultdict(float)
    completed_returns = []
    total_env_steps   = 0

    print("=" * 80)
    print("PyQuaticus  --  MAPPO training")
    print(f"  team_size       : {args.team_size}  "
          f"(blue={blue_agents}, red={red_agents})")
    print(f"  global_obs_dim  : {OBS_DIM * args.team_size}  "
          f"({OBS_DIM} x {args.team_size})")
    print(f"  reward_mode     : {args.reward_mode}")
    print(f"  shared_policy   : {args.shared_policy}")
    print(f"  iterations      : {args.iterations}")
    print(f"  rollout_len     : {ROLLOUT_LEN}")
    print(f"  sim_speedup     : {args.sim_speedup}")
    print(f"  max_score       : {args.max_score}")
    print(f"  max_time        : {args.max_time}")
    print(f"  tagging_cooldown: {args.tagging_cooldown}")
    print(f"  device          : {DEVICE}")
    obs_dict, info = env.reset(seed=args.seed)
    #print observation space and action space for debugging
    print(f"  Observation space: {env.observation_spaces}")
    print(f"  Action space     : {env.action_spaces}")
    print("=" * 80)

    dones       = {a: False for a in blue_agents}
    t0          = time.time()



    try:
        for iteration in range(args.iterations):
            iter_start = time.time()
            if iteration % 50 == 0:
                env.max_time += 100  # <-- optional curriculum: increase episode length over time
                mappo.change_buffer_size(ROLLOUT_LEN + 10)  # <-- optional curriculum: increase rollout length over time
            # ── Collect ROLLOUT_LEN environment steps ──────────────────
            has_ever_captured = False
            for _ in range(ROLLOUT_LEN):
                blue_obs = {a: obs_dict.get(a, np.zeros(OBS_DIM, dtype=np.float32))
                            for a in blue_agents}
                red_obs  = {a: obs_dict[a] for a in red_agents if a in obs_dict}

                blue_actions, log_probs, values, obs_arr, global_obs = \
                    mappo.select_actions(blue_obs)
                red_actions = red_policy.act(red_obs)

                next_obs, rewards, terminations, truncations, info = env.step(
                    {**blue_actions, **red_actions}
                )

                # has_ever_captured = not has_ever_captured and sum(info[ag_id]["global_state"]["captures"] for ag_id in blue_agents) > 0


                dones = {a: terminations.get(a, False) or truncations.get(a, False)
                         for a in blue_agents}


                for a in blue_agents:
                    if info[a]["global_state"]["blue_team_score"] > 0 and not has_ever_captured:
                        print(f"First capture by {a} at iter {iteration}, env steps {total_env_steps}")
                        # has_ever_captured = True
                        # rewards[a] += 15.0  # add bonus to current reward for proper credit assignment
                    ep_rewards[a] += rewards.get(a, 0.0)

                mappo.store(obs_arr, global_obs, blue_actions,
                            log_probs, rewards, values, dones)

                total_env_steps += len(blue_actions) + len(red_actions)
                obs_dict         = next_obs

                if not obs_dict or all(dones.values()):
                    mean_ret = float(np.mean([ep_rewards[a] for a in blue_agents]))
                    completed_returns.append(mean_ret)
                    ep_rewards = defaultdict(float)
                    # obs_dict, _ = env.reset()
                    obs, info = random_reset(env, seed=args.seed)               # reproducible

                    dones        = {a: False for a in blue_agents}

            # ── PPO update ─────────────────────────────────────────────
            last_blue_obs = {a: obs_dict.get(a, np.zeros(OBS_DIM, dtype=np.float32))
                             for a in blue_agents}
            metrics   = mappo.update(last_blue_obs, dones)
            iter_time = time.time() - iter_start
            mean_ret  = np.mean(completed_returns) 
            
            with torch.no_grad():
                obs,info = env.reset(seed=args.seed)
                

            print(f"\nTraining iteration : {iteration}")
            print(f"Iteration time     : {iter_time:.2f} s")
            print(f"Mean episode rew   : {mean_ret}")
            print(f"  pg_loss={metrics['pg_loss']:.5f}  "
                  f"v_loss={metrics['v_loss']:.5f}  "
                  f"entropy={metrics['entropy']:.5f}  "
                  f"clip_frac={metrics['clip_frac']:.3f}  "
                  f"total_steps={total_env_steps}")
            
            rewards_tab.append(mean_ret)
            pg_losses.append(metrics['pg_loss'])
            v_losses.append(metrics['v_loss'])
            entropies.append(metrics['entropy'])
            clip_fracs.append(metrics['clip_frac'])

            if args.checkpoint_every > 0 and iteration % args.checkpoint_every == 0:
                ckpt = os.path.join(save_root, f"ts{args.team_size}_iter{iteration}",
                                    "mappo.pt")
                mappo.save(ckpt)

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    finally:
        mappo.save(os.path.join(save_root, f"ts{args.team_size}_final", "mappo.pt"))
        env.close()
        print("Training finished.")
        
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.plot(rewards_tab)
        plt.title("Rewards")
        plt.xlabel("Iteration")
        plt.ylabel("Mean Reward")
        #save the rewards plot
        plt.savefig(os.path.join(save_root, f"ts{args.team_size}_rewards.png"))

        plt.subplot(1, 3, 2)
        plt.plot(pg_losses)
        plt.title("Policy Loss")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        #save the policy loss plot
        plt.savefig(os.path.join(save_root, f"ts{args.team_size}_pg_loss.png"))

        plt.subplot(1, 3, 3)
        plt.plot(v_losses)
        plt.title("Value Loss")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        #save the value loss plot
        plt.savefig(os.path.join(save_root, f"ts{args.team_size}_v_loss.png"))

        # plt.tight_layout()
        # plt.show()


    return mappo



def train_self_play(args):
    rewards_tab=[]
    pg_losses=[]
    v_losses=[]
    entropies=[]
    clip_fracs=[]
    scores_tab=[]
    test_scores_tab=[]
    test_rewards_tab=[]

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    global OBS_DIM
    global ROLLOUT_LEN
    OBS_DIM = get_dims(args.team_size)

    blue_agents, red_agents = make_agent_lists(args.team_size)

    reward_config = build_reward_config(args.reward_mode, blue_agents, red_agents)
    env           = make_env(args, reward_config, normalized=True)

    mappo         = MAPPO(blue_agents=blue_agents, shared_policy=args.shared_policy, OBS_DIM=OBS_DIM)
    mappo_hist    = []
    # mappo.load(os.path.join(".", "mappo_checkpoints", f"ts{args.team_size}_final", "mappo.pt"))

    save_root = os.path.join(".", "mappo_2v2_self_play_2")
    os.makedirs(save_root, exist_ok=True)

    ep_rewards        = defaultdict(float)
    completed_returns = []
    total_env_steps   = 0

    print("=" * 80)
    print("PyQuaticus  --  MAPPO training")
    print(f"  team_size       : {args.team_size}  "
          f"(blue={blue_agents}, red={red_agents})")
    print(f"  global_obs_dim  : {OBS_DIM * args.team_size}  "
          f"({OBS_DIM} x {args.team_size})")
    print(f"  reward_mode     : {args.reward_mode}")
    print(f"  shared_policy   : {args.shared_policy}")
    print(f"  iterations      : {args.iterations}")
    print(f"  rollout_len     : {ROLLOUT_LEN}")
    print(f"  sim_speedup     : {args.sim_speedup}")
    print(f"  max_score       : {args.max_score}")
    print(f"  max_time        : {args.max_time}")
    print(f"  tagging_cooldown: {args.tagging_cooldown}")
    print(f"  device          : {DEVICE}")
    obs_dict, info = env.reset(seed=args.seed)
    #print observation space and action space for debugging
    print(f"  Observation space: {env.observation_spaces}")
    print(f"  Action space     : {env.action_spaces}")
    print("=" * 80)

    dones       = {a: False for a in blue_agents}
    t0          = time.time()



    try:
        for iteration in range(args.iterations):
            iter_start = time.time()
            if iteration> 0 and iteration % 25 == 0:
                mappo_cp = MAPPO(blue_agents=red_agents, shared_policy=args.shared_policy, OBS_DIM=OBS_DIM)
                for aid,aid2 in zip(red_agents, blue_agents):
                    mappo_cp.actors[aid].load_state_dict(mappo.actors[aid2].state_dict())
                mappo_cp.critic.load_state_dict(mappo.critic.state_dict())
                to_be_removed = len(mappo_hist) > 15
                if to_be_removed:
                    mappo_hist.pop(np.random.randint(len(mappo_hist)))
                mappo_hist.append(mappo_cp)
                
            optional = {"normalize_obs":True, "normalize_state":True}
            idx = np.random.randint(len(mappo_hist)) if mappo_hist else None
            red_policy = mappo_hist[idx] if idx is not None else RandomOpponent(env.action_spaces, red_agents)                
            obs_dict, info = env.reset(options=optional)  # normalized obs for self-play
            dones        = {a: False for a in blue_agents}
            
            for _ in range(ROLLOUT_LEN):
                blue_obs = {a: obs_dict.get(a, np.zeros(OBS_DIM, dtype=np.float32))
                            for a in blue_agents}
                red_obs  = {a: obs_dict[a] for a in red_agents if a in obs_dict}

                blue_actions, log_probs, values, obs_arr, global_obs = \
                    mappo.select_actions(blue_obs)
                red_actions = red_policy.act(red_obs)

                next_obs, rewards, terminations, truncations, info = env.step(
                    {**blue_actions, **red_actions}
                )

                dones = {a: terminations.get(a, False) or truncations.get(a, False)
                         for a in blue_agents}

                for a in blue_agents:
                    ep_rewards[a] += rewards.get(a, 0.0)

                mappo.store(obs_arr, global_obs, blue_actions,
                            log_probs, rewards, values, dones)



                total_env_steps += len(blue_actions) + len(red_actions)
                obs_dict         = next_obs

                if not obs_dict or all(dones.values()):
                    mean_ret = float(np.mean([ep_rewards[a] for a in blue_agents]))
                    completed_returns.append(mean_ret)
                    ep_rewards = defaultdict(float)
                    obs_dict, _ = env.reset(options=optional)  # normalized obs for self-play
                    dones        = {a: False for a in blue_agents}

            # ── PPO update ─────────────────────────────────────────────
            last_blue_obs = {a: obs_dict.get(a, np.zeros(OBS_DIM, dtype=np.float32))
                             for a in blue_agents}
            metrics   = mappo.update(last_blue_obs, dones)
            iter_time = time.time() - iter_start
            mean_ret  = np.mean(completed_returns) 


            # print(completed_returns)
            # print(mean_ret)     
            print(f"\nTraining iteration : {iteration}")
            print(f"Iteration time     : {iter_time:.2f} s")
            print(f"Mean episode rew   : {mean_ret}")
            print(f"  pg_loss={metrics['pg_loss']:.5f}  "
                  f"v_loss={metrics['v_loss']:.5f}  "
                  f"entropy={metrics['entropy']:.5f}  "
                  f"clip_frac={metrics['clip_frac']:.3f}  "
                  f"total_steps={total_env_steps}")
            
            rewards_tab.append(mean_ret)
            pg_losses.append(metrics['pg_loss'])
            v_losses.append(metrics['v_loss'])
            entropies.append(metrics['entropy'])
            clip_fracs.append(metrics['clip_frac'])

            if args.checkpoint_every > 0 and iteration % args.checkpoint_every == 0:
                ckpt = os.path.join(save_root, f"ts{args.team_size}_iter{iteration}",
                                    "mappo.pt")
                mappo.save(ckpt)



            x, inf = env.reset(options=optional) 
            red_policy_test    = HeuristicOpponent(env.action_spaces, red_agents,env)
            done = False
            tmp_rwd = []
            while not done:
                blue_obs = {a: x.get(a, np.zeros(OBS_DIM, dtype=np.float32))
                            for a in mappo.blue_agents}
                red_obs  = {a: x.get(a, np.zeros(OBS_DIM, dtype=np.float32))
                            for a in red_agents}
                
                blue_actions = mappo.act(blue_obs)
                red_actions = red_policy_test.act(red_obs,info=inf)

                x, rewards, terminations, truncations, inf = env.step(
                    {**blue_actions, **red_actions}
                )
                tmp_rwd.append(sum(rewards.get(a, 0.0) for a in mappo.blue_agents))

                done = any(terminations.get(a, False) or truncations.get(a, False)
                        for a in mappo.blue_agents)
            print(f"Final test score against heuristic opponent: {info[blue_agents[0]]['unnorm_obs']['team_score']} - {info[blue_agents[0]]['unnorm_obs']['opponent_score']}")

            test_scores_tab.append(info[blue_agents[0]]['unnorm_obs']['team_score'] - info[blue_agents[0]]['unnorm_obs']['opponent_score'])
            test_rewards_tab.append(np.mean(tmp_rwd))


    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    finally:
        mappo.save(os.path.join(save_root, f"ts{args.team_size}_final", "mappo.pt"))
        env.close()
        print("Training finished.")
        
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.plot(rewards_tab)
        plt.title("Rewards")
        plt.xlabel("Iteration")
        plt.ylabel("Mean Reward")
        #save the rewards plot
        # plt.savefig(os.path.join(save_root, f"ts{args.team_size}_rewards.png"))

        plt.subplot(1, 3, 2)
        plt.plot(pg_losses)
        plt.title("Policy Loss")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        #save the policy loss plot
        # plt.savefig(os.path.join(save_root, f"ts{args.team_size}_pg_loss.png"))

        plt.subplot(1, 3, 3)
        plt.plot(v_losses)
        plt.title("Value Loss")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        #save the value loss plot
        plt.savefig(os.path.join(save_root, f"ts{args.team_size}_v_loss.png"))

        # plt.tight_layout()
        # plt.show()

    df = pd.DataFrame({
        "mean_reward": rewards_tab,
        "pg_loss": pg_losses,
        "v_loss": v_losses,
        "entropy": entropies,
        "clip_frac": clip_fracs,
        "test_score": test_scores_tab,
        "test_reward": test_rewards_tab
    })        
            
    # global ITERATION_COUNTER
    # ITERATION_COUNTER += 1      
    df.to_csv(f"training/metrics_it_{args.team_size}v{args.team_size}.csv", index=False)
    return mappo


# ─────────────────────────────────────────────────────────────────────────────
#  Hyperparameter sweep with Optuna
# ─────────────────────────────────────────────────────────────────────────────

def objective(trial):
    global HIDDEN_SIZE
    global ROLLOUT_LEN
    global N_EPOCHS
    global MINIBATCH_SIZE
    global GAMMA
    global GAE_LAMBDA
    global CLIP_EPS
    global VF_COEF
    global ENT_COEF
    global MAX_GRAD_NORM
    global LR_ACTOR
    global LR_CRITIC
    
    # HIDDEN_SIZE    = trial.suggest_int("HIDDEN_SIZE", 256, 1024) 
    ROLLOUT_LEN    = trial.suggest_int("ROLLOUT_LEN", 512, 2048)
    N_EPOCHS       = trial.suggest_int("N_EPOCHS", 10, 50)
    MINIBATCH_SIZE = trial.suggest_int("MINIBATCH_SIZE", 256, 1024)
    GAMMA          = trial.suggest_float("GAMMA", 0.95, 0.99)
    GAE_LAMBDA     = trial.suggest_float("GAE_LAMBDA", 0.90, 0.99)
    CLIP_EPS       = trial.suggest_float("CLIP_EPS", 0.1, 0.3)
    VF_COEF        = trial.suggest_float("VF_COEF", 0.4, 0.6)
    ENT_COEF       = trial.suggest_float("ENT_COEF", 0.005, 0.015)
    MAX_GRAD_NORM  = trial.suggest_float("MAX_GRAD_NORM", 5.0, 15.0)
    LR_ACTOR       = trial.suggest_float("LR_ACTOR", 1e-4, 1e-3)
    LR_CRITIC      = trial.suggest_float("LR_CRITIC", 1e-4, 1e-3)


    rewards_tab=[]
    pg_losses=[]
    v_losses=[]
    entropies=[]
    clip_fracs=[]
    scores = []

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    global OBS_DIM
    OBS_DIM = get_dims(args.team_size)

    blue_agents, red_agents = make_agent_lists(args.team_size)

    reward_config = build_reward_config(args.reward_mode, blue_agents, red_agents)
    env           = make_env(args, reward_config, normalized=True)

    mappo         = MAPPO(blue_agents=blue_agents, shared_policy=args.shared_policy, OBS_DIM=OBS_DIM)
    mappo_hist    = []
    # mappo.load(os.path.join(".", "mappo_checkpoints", f"ts{args.team_size}_final", "mappo.pt"))

    # save_root = os.path.join(".", "mappo_checkpoints_2v2_self_play_2")
    # os.makedirs(save_root, exist_ok=True)

    ep_rewards        = defaultdict(float)
    completed_returns = []
    total_env_steps   = 0

    print("=" * 80)
    print("PyQuaticus  --  MAPPO training")
    print(f"  team_size       : {args.team_size}  "
          f"(blue={blue_agents}, red={red_agents})")
    print(f"  global_obs_dim  : {OBS_DIM * args.team_size}  "
          f"({OBS_DIM} x {args.team_size})")
    print(f"  reward_mode     : {args.reward_mode}")
    print(f"  shared_policy   : {args.shared_policy}")
    print(f"  iterations      : {args.iterations}")
    print(f"  rollout_len     : {ROLLOUT_LEN}")
    print(f"  sim_speedup     : {args.sim_speedup}")
    print(f"  max_score       : {args.max_score}")
    print(f"  max_time        : {args.max_time}")
    print(f"  tagging_cooldown: {args.tagging_cooldown}")
    print(f"  device          : {DEVICE}")
    obs_dict, info = env.reset(seed=args.seed)
    #print observation space and action space for debugging
    print(f"  Observation space: {env.observation_spaces}")
    print(f"  Action space     : {env.action_spaces}")
    print("=" * 80)

    dones       = {a: False for a in blue_agents}
    t0          = time.time()



    try:
        for iteration in range(args.iterations):
            iter_start = time.time()
            if iteration> 0 and iteration % 25 == 0:
                mappo_cp = MAPPO(blue_agents=red_agents, shared_policy=args.shared_policy, OBS_DIM=OBS_DIM)
                for aid,aid2 in zip(red_agents, blue_agents):
                    mappo_cp.actors[aid].load_state_dict(mappo.actors[aid2].state_dict())
                mappo_cp.critic.load_state_dict(mappo.critic.state_dict())
                to_be_removed = len(mappo_hist) > 15
                if to_be_removed:
                    mappo_hist.pop(np.random.randint(len(mappo_hist)))
                mappo_hist.append(mappo_cp)
                
            optional = {"normalize_obs":True, "normalize_state":True}
            idx = np.random.randint(len(mappo_hist)) if mappo_hist else None
            red_policy = mappo_hist[idx] if idx is not None else RandomOpponent(env.action_spaces, red_agents)                
            obs_dict, info = env.reset(options=optional)  # normalized obs for self-play
            dones        = {a: False for a in blue_agents}
            

            for _ in range(ROLLOUT_LEN):
                blue_obs = {a: obs_dict.get(a, np.zeros(OBS_DIM, dtype=np.float32))
                            for a in blue_agents}
                red_obs  = {a: obs_dict[a] for a in red_agents if a in obs_dict}

                blue_actions, log_probs, values, obs_arr, global_obs = \
                    mappo.select_actions(blue_obs)
                red_actions = red_policy.act(red_obs)

                next_obs, rewards, terminations, truncations, info = env.step(
                    {**blue_actions, **red_actions}
                )

                dones = {a: terminations.get(a, False) or truncations.get(a, False)
                         for a in blue_agents}

                for a in blue_agents:
                    ep_rewards[a] += rewards.get(a, 0.0)

                mappo.store(obs_arr, global_obs, blue_actions,
                            log_probs, rewards, values, dones)



                total_env_steps += len(blue_actions) + len(red_actions)
                obs_dict         = next_obs

                if not obs_dict or all(dones.values()):
                    mean_ret = float(np.mean([ep_rewards[a] for a in blue_agents]))
                    completed_returns.append(mean_ret)
                    ep_rewards = defaultdict(float)
                    obs_dict, _ = env.reset(options=optional)  # normalized obs for self-play
                    dones        = {a: False for a in blue_agents}

            # ── PPO update ─────────────────────────────────────────────
            last_blue_obs = {a: obs_dict.get(a, np.zeros(OBS_DIM, dtype=np.float32))
                             for a in blue_agents}
            metrics   = mappo.update(last_blue_obs, dones)
            iter_time = time.time() - iter_start
            mean_ret  = np.mean(completed_returns) 


            # print(completed_returns)
            # print(mean_ret)     
            print(f"\nTraining iteration : {iteration}")
            print(f"Iteration time     : {iter_time:.2f} s")
            print(f"Mean episode rew   : {mean_ret}")
            print(f"  pg_loss={metrics['pg_loss']:.5f}  "
                  f"v_loss={metrics['v_loss']:.5f}  "
                  f"entropy={metrics['entropy']:.5f}  "
                  f"clip_frac={metrics['clip_frac']:.3f}  "
                  f"total_steps={total_env_steps}")
            
            rewards_tab.append(mean_ret)
            pg_losses.append(metrics['pg_loss'])
            v_losses.append(metrics['v_loss'])
            entropies.append(metrics['entropy'])
            clip_fracs.append(metrics['clip_frac'])


            x, inf = env.reset(options=optional) 
            red_policy_test = HeuristicOpponent(env.action_spaces, red_agents,env)
            done = False
            test_rewarssds = []
            while not done:
                blue_obs = {a: x.get(a, np.zeros(OBS_DIM, dtype=np.float32))
                            for a in mappo.blue_agents}
                red_obs  = {a: x.get(a, np.zeros(OBS_DIM, dtype=np.float32))
                            for a in red_agents}
                
                blue_actions = mappo.act(blue_obs)
                red_actions = red_policy_test.act(red_obs,info=inf)

                x, rewards, terminations, truncations, inf = env.step(
                    {**blue_actions, **red_actions}
                )
                test_rewarssds.append(float(np.mean([rewards[a] for a in blue_agents])))
                done = any(terminations.get(a, False) or truncations.get(a, False)
                        for a in mappo.blue_agents)
            print(f"Final test score against heuristic opponent: {info[blue_agents[0]]['unnorm_obs']['team_score']} - {info[blue_agents[0]]['unnorm_obs']['opponent_score']}")
            test_reward = np.mean(test_rewarssds)
            print(f"Mean test reward across episode: {test_reward}")
            score  = info[blue_agents[0]]['unnorm_obs']['team_score'] - info[blue_agents[0]]['unnorm_obs']['opponent_score']
            scores.append(score)
            trial.report(test_reward, iteration)
            
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    finally:
        env.close()
        print("Training finished.")
        #save mean reward tab , pg loss and v loss for all iterations in a csv file

        df = pd.DataFrame({
            "mean_reward": rewards_tab,
            "pg_loss": pg_losses,
            "v_loss": v_losses,
            "entropy": entropies,
            "clip_frac": clip_fracs,
            "scores": scores 
        })        
                
        global ITERATION_COUNTER
        ITERATION_COUNTER += 1      
        df.to_csv(f"optuna_vals/metrics_it_{ITERATION_COUNTER}.csv", index=False)



    return score

# ─────────────────────────────────────────────────────────────────────────────
#  Test loop (runs a single episode with rendering using a trained MAPPO policy)
# ─────────────────────────────────────────────────────────────────────────────

def test(args):
    OBS_DIM = get_dims(args.team_size)
    
    blue_agents, red_agents = make_agent_lists(args.team_size)   
    trained_mappo = MAPPO(blue_agents=blue_agents, shared_policy=args.shared_policy, OBS_DIM=OBS_DIM)
    # trained_mappo.load(os.path.join(".", "mappo_checkpoints", f"ts{args.team_size}_final", "mappo.pt"))
    trained_mappo.load("./mappo_checkpoints_2v2_self_play/ts2_final/mappo.pt")
    
    red_policy = MAPPO(blue_agents=red_agents, shared_policy=args.shared_policy, OBS_DIM=OBS_DIM)
    red_policy.load("./mappo_checkpoints_2v2_self_play/ts2_final/mappo.pt")
    
    
    reward_config = build_reward_config(args.reward_mode, blue_agents, red_agents)
    env           = make_env(args, reward_config,normalized=True)
    # obs_dict, info = env.reset(seed=args.seed)
    obs_dict, info = random_reset(env, seed=args.seed,normalize_obs=True,normalize_state=True)               # reproducible

    # red_policy = RandomOpponent(env.action_spaces, red_agents)
    red_policy    = HeuristicOpponent(env.action_spaces, red_agents,env)
    done = False
    while not done:
        blue_obs = {a: obs_dict.get(a, np.zeros(OBS_DIM, dtype=np.float32))
                    for a in trained_mappo.blue_agents}
        # red_obs  = {a: obs_dict[a] for a in red_policy.red_agents if a in obs_dict}

        # red_obs  = {a: obs_dict.get(a, np.zeros(OBS_DIM, dtype=np.float32))
        #             for a in red_policy.red_agents if a in obs_dict}
        red_obs  = {a: obs_dict.get(a, np.zeros(OBS_DIM, dtype=np.float32))
                    for a in red_agents}

        blue_actions, _, _, _, _ = trained_mappo.select_actions(blue_obs)
        # blue_actions = trained_mappo.act_greedy(blue_obs)

        # red_actions = red_policy.act(red_obs)
        red_actions = red_policy.act(red_obs,info=info)


        obs_dict, rewards, terminations, truncations, info = env.step(
            {**blue_actions, **red_actions}
        )

        done = any(terminations.get(a, False) or truncations.get(a, False)
                   for a in trained_mappo.blue_agents)
    env.close()

# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a NvN MAPPO policy in PyQuaticus (N = 1..4)"
    )
    parser.add_argument("--team-size",        type=int, default=3,
                        choices=[1, 2, 3, 4],
                        help="Number of agents per team (1-4). "
                             "Blue = agent_0..N-1, Red = agent_N..2N-1")
    parser.add_argument("--render",           action="store_true",
                        help="Enable human rendering")
    parser.add_argument("--reward-mode",      type=str, default="mixed",
                        choices=["baseline", "aggressive", "defensive", "balanced", "mixed"],
                        help="Reward design for the blue agents")
    parser.add_argument("--shared-policy",    action="store_true",
                        help="If set, all blue agents share one MAPPO actor")
    parser.add_argument("--iterations",       type=int, default=10,
                        help="Number of MAPPO training iterations")
    parser.add_argument("--checkpoint-every", type=int, default=10,
                        help="Save checkpoint every N iterations")
    parser.add_argument("--sim-speedup",      type=int, default=8,
                        help="Environment speedup factor")
    parser.add_argument("--max-score",        type=int, default=2,
                        help="Episode ends when a team reaches this score")
    parser.add_argument("--max-time",         type=int, default=200,
                        help="Episode time horizon (seconds)")
    parser.add_argument("--tagging-cooldown", type=int, default=30,
                        help="Tagging cooldown (seconds)")
    parser.add_argument("--seed",             type=int, default=42,
                        help="Random seed")
    parser.add_argument("--test",             action="store_true",
                        help="Run a quick test with 1 iteration and with rendering")
    parser.add_argument("--self-play",       action="store_true",
                        help="Train with self-play (red team is historical blue policies) instead of a fixed random opponent")
    parser.add_argument("--optuna-sweep",    action="store_true",
                        help="Run Optuna hyperparameter sweep (overrides other flags)")

    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    if args.test:  
        args.render = True
        test(args)
    elif args.self_play:
        train_self_play(args)
    elif args.optuna_sweep:
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=25, timeout=3600*2+1800)  # e.g. 100 trials or 1 hour max
        with open("optuna_study_results.txt", "w") as f:
            f.write("Optuna Hyperparameter Sweep Results\n")
            f.write("Study statistics:\n")
            f.write(f"  Number of finished trials: {len(study.trials)}\n")
            f.write(f"  Number of pruned trials: {len(study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.PRUNED]))}\n")
            f.write(f"  Number of complete trials: {len(study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE]))}\n")
            
            
            f.write(f"Best trial: {study.best_trial.number}\n")
            f.write(f"Best value (score): {study.best_trial.value}\n")
            f.write("Best hyperparameters:\n")
            for key, value in study.best_trial.params.items():
                f.write(f"  {key}: {value}\n")
                
    else:
        train(args)

    # To run the trained model, use the following command:
    # python projectv1.py --self-play --team-size 2 --reward-mode mixed --iterations 1000 --checkpoint-every 500 --max-time 700 --max-score 5 
    # python projectv1.py --self-play --team-size 3 --reward-mode mixed --iterations 1000 --checkpoint-every 500 --max-time 700 --max-score 5
    # python projectv1.py --self-play --team-size 4 --reward-mode mixed --iterations 1000 --checkpoint-every 500 --max-time 700 --max-score 5
    
     
    # python mappo_pyquaticus.py --team-size 3 --reward-mode aggressive --iterations 150 --checkpoint-every 50 
    # python mappo_pyquaticus.py --reward-mode aggressive --max-time 1500 --max-score 5 --checkpoint-every 50 --max-time 300 --iterations 2000
    # python rl_test/mappo_pyquaticus.py --team-size 2 --reward-mode mixed --iterations 1000 --checkpoint-every 100 --max-time 300 --max-score 5 --self-play