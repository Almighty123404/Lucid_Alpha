"""Calibrated generator parameters (edges, regimes, GARCH, stress/bear windows, tails)."""
import numpy as np


EDGE = {
    'rev5': -0.00045,
    'sent': 0.00011,
    'mom120': 0.00012,
    'skew': -0.00025,
    'quality': 0.00016,
    'lowvol': 0.00008,
    'fmom': 0.00013,
    'lev': 0.00020,
    # Cashflow-yield level edge (user alpha #3). Calibrated once (2026-09-07):
    # 0.00012 puts the ts_rank(cashflow/cap) leg at clearly positive Sharpe
    # without dominating quality/momentum legs. Do NOT retune per-alpha.
    'cfo': 0.00012,
    # PEAD drift edge (C5, added 2026-QFC review): post-announcement drift in
    # the direction of the revision surprise. Direction verified by A/B
    # (EDGE on vs off: revision-drift alpha +0.71 -> +1.63); magnitude
    # UNCALIBRATED (no real event-return shapes yet) — flagged like RR-11,
    # do NOT retune per-alpha.
    'pead': 0.00010,
    # Goodwill burden (SSRN-3292675: GTS negatively predicts, ~0.58%/mo
    # long-short ≈ 1.4bps/day/z): direction-first like RR-11, magnitude
    # UNCALIBRATED, do NOT retune per-alpha.
    'goodwill': -0.00010,
}


REGIME = {2020: 1.5, 2021: 0.5, 2022: 1.0}


# Base-process realism (audit 2026-09-06, items 10-12, one coherent pass).
# Replaces the static MOM_MULT/REV_MULT year dummies (deleted — they were an
# admitted interim): the EDGE crisis response is now a PORTABLE trailing gate,
# so any crash, synthetic or real, triggers it; no calendar lookup anywhere.
# (11) f_m is GJR-GARCH(1,1)-t, not i.i.d.: sig2 = w + a*e^2 + g*e^2*I(e<0) +
#      b*sig2, z ~ t(nu) scaled to unit variance. Textbook equity-daily
#      (a~0.07, b~0.87, g~0.08, nu=7; stationarity a+b+g/2<1). Rationale: an
#      i.i.d. Gaussian base never enters the state any portable panic gate
#      detects (both tested gates fired P=0.00 on synthetic) — fix base first.
#      NOTE: GARCH clusters amplitude, not rank churn; churn comes from (12).
# STRESS: one DATED stress episode (COVID crash 2020-02-24..2020-03-31: drift
#      + vol multiplier on f_m). Dated, not a year dummy on the edge: without
#      a dated stress no seed reliably puts a crash in 2020 and the falsifier
#      could not test the gate. 2019-style calm-market failures stay unmodeled.
# (10) Panic gate (trailing only): panic = (126d drawdown < -0.15) AND
#      (126d trailing vol > 2x trailing median), 5d-majority hysteresis.
#      mom_mult = -1 / rev_mult = 0.5 in panic (shootout-winning magnitudes:
#      full -1 flip robust across seeds, -0.5 not; reversal dampened per
#      crowded-reversal evidence, NOT strengthened). Calibrated so
#      P(panic|synthetic) ~= P(panic|real) ~ 1-5%.
# (12) Churn package — NEUTRALIZED 2026-09-06 (sweep_tmp.py): a 2x2 sensitivity
#      sweep (MICRO_K 0.15/0.4 x BETA_RW 0.008/0.02) moved E2 turnover <=0.1pp
#      while halving reversal Sharpe — base churn does NOT drive E2 turnover;
#      turnover is controlled by the decay setting (decay 2 = 25.0% vs real
#      27.6%), so comparisons must be DECAY-MATCHED. Static betas + no micro
#      noise (parsimony). Kept (mild, documented): idio-vol co-movement,
#      phi 0.92, jumps 0.006.
MU_M, SIG_BAR = 0.0003, 0.012


GARCH_A, GARCH_B, GJR_G, GARCH_NU = 0.07, 0.87, 0.08, 7


GARCH_SIG_CAP, GARCH_Z_CAP = 0.05, 5.0


STRESS_START, STRESS_END = np.datetime64('2020-02-24'), np.datetime64('2020-03-31')


STRESS_DRIFT, STRESS_VOL = -0.008, 2.0


# 2022 bear grind (S&P -19%, persistent): mild daily bleed + elevated vol for
# most of 2022. Real-anchored like STRESS (not an edge year dummy): it keeps
# the trailing gate firing through 2022 so momentum prints negative years the
# way real 2022 (-0.60) did. Without it the gate only ever fires in Mar-2020
# and no simulated year can go negative — the original Bug-2 complaint.
BEAR_START, BEAR_END = np.datetime64('2022-01-03'), np.datetime64('2022-10-31')


BEAR_DRIFT, BEAR_VOL = -0.0024, 1.75


PANIC_DD, PANIC_VR, PANIC_SMOOTH = -0.10, 2.5, 5


MOM_PANIC, MOM_CALM = -1.0, 1.0


REV_PANIC, REV_CALM = 0.5, 1.0


# L1 statistics (Phase 4, Agent 2 blueprint):
# (a) 2-state vol chain (SIMULATED, never fitted): calm mult 1.0 / crisis
#     mult 2.0 on market vol, sticky transitions P=[[0.985,0.015],[0.10,0.90]].
#     Exogenous stochastic crisis clustering beyond the dated episodes; the
#     panic gate keys off realized vol/drawdown, never the latent state.
# (b) Common tail mixer: one chi-square draw per day rescales ALL cross-
#     sectional innovations (t-copula-with-identity dependence: joint fat-tail
#     days, symmetric). Clayton-asymmetric lower-tail coupling explicitly
#     deferred (crashes are asymmetric; t is not) — logged limitation.
CHAIN_P = ((0.985, 0.015), (0.10, 0.90))


CHAIN_MULT = (1.0, 2.0)


TAIL_NU = 6


BETA_RW, MICRO_K = 0.0, 0.0


SENT_PHI, SENT_JUMP_P = 0.92, 0.006


# Calibration instrumentation (not a model param): last generate() call's
# panic rate overall + in-2020, for gate fire-rate checks. Read-only usage.
LAST_PANIC_RATE = {'overall': None, 'y2020': None}


# Field staleness (institutional data-integrity note, Phase 2): daily =
# close/open/high/low/volume/returns/buzz/IV (IV + sentiment gated by
# coverage masks); quarterly-step = ebitda/sales/debt/assets/currents (63d
# forward-fill, innovations quarterly); static characteristic = margin/lev/
# skew0/quality_z/skew_z/lev_z/sector/industry/size (no time variation).
# adv20 trails 20d. Consumers must not treat quarterly/static fields as news.
#
# Phase 2: delistings. ~2%/yr of names delist on a random post-2020 date:
# -50% print on the delist day, then NaN close/volume (pasteurization drops
# them; point-in-time universe + flat thin-days handle the rest). Without
# this the panel is survivorship-free by construction and concentration/
# turnover never face the dropout churn real books do.
DELIST_P = 0.02
