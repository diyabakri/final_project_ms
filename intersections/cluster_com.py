"""Cluster and grain mode constants and thresholds."""

from __future__ import annotations

MARK_NOT_CLUSTER: int = -10_000_000

# Cluster modes
cluster_mode_type: int = 1
cluster_mode_cna: int = 2
cluster_mode_acna: int = 3
cluster_mode_mol: int = 4
cluster_mode_acntv: int = 5
cluster_mode_max: int = 9

# Grain modes
grain_mode_cnt: int = 10
grain_mode_acnt: int = 11
grain_mode_type: int = 12
grain_mode_ptype: int = 13
grain_mode_diff: int = 15
grain_mode_acntv: int = 16

nreq_mark: int = 13
nreq_mark2: int = 13
n_tomark: int = 13

n_min_clstr: int = 0

minctype: int = 0
maxctype: int = 4
