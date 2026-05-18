"""
Balance / stability metrics derived from upper-back IMU data.

All metrics are *exploratory proxies* for biomechanical balance, not validated
clinical scores. They are designed for:
  - within-athlete comparisons over time (is she wobblier this week?)
  - within-session trend (does stability degrade with fatigue?)
  - left/right asymmetry (is one side worse than the other?)

Not for absolute cross-athlete comparison.

Three metric families:

1. LANDING STABILITY (after jumps)
     - settle_time_s   : seconds for |a| to return to within tolerance of 1g
     - wobble_rms      : RMS of (|a| - 1g) over the post-landing window
     - orientation_dev : max change in roll/pitch during the post-landing window

2. POST-COD STABILITY (after changes of direction)
     - settle_time_s
     - wobble_rms
     - orientation_dev

3. SHOT BALANCE (during swings)
     - peak_lean_deg : how far the torso tilted during the swing window
     - post_swing_wobble : RMS accel for 1 s after swing peak

ASYMMETRY index is computed at session level by comparing the same metric
between left vs right movements (e.g. left vs right COD wobble).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SAMPLE_HZ = 100


def _window_indices(centre_idx: int, n: int, pre_s: float, post_s: float) -> tuple[int, int]:
    """Return inclusive [start, end) indices around centre, clamped to array bounds."""
    start = max(0, int(centre_idx - pre_s * SAMPLE_HZ))
    end = min(n, int(centre_idx + post_s * SAMPLE_HZ))
    return start, end


def _settle_time(mag_window: np.ndarray, baseline: float = 1.0, tolerance: float = 0.15) -> float:
    """
    Time (s) until |a| stays within `tolerance` of baseline for at least 100 ms.

    Returns the window duration if it never settles (an honest upper bound,
    not NaN, so the metric is comparable).
    """
    if len(mag_window) < 10:
        return len(mag_window) / SAMPLE_HZ
    within = np.abs(mag_window - baseline) < tolerance
    # Need 10 consecutive within-tolerance samples (100 ms)
    run_length = 0
    for i, ok in enumerate(within):
        if ok:
            run_length += 1
            if run_length >= 10:
                # Settled at the start of the run
                return max(0.0, (i - 9) / SAMPLE_HZ)
        else:
            run_length = 0
    return len(mag_window) / SAMPLE_HZ


def _wobble_rms(mag_window: np.ndarray, baseline: float = 1.0) -> float:
    """RMS deviation from baseline gravity. Higher = more torso oscillation."""
    if len(mag_window) == 0:
        return np.nan
    return float(np.sqrt(np.mean((mag_window - baseline) ** 2)))


def _orientation_deviation(roll_window: np.ndarray, pitch_window: np.ndarray) -> float:
    """
    Max change in orientation during the window, as a single scalar in degrees.

    Defined as sqrt(roll_range^2 + pitch_range^2) — peak-to-peak in the
    roll/pitch plane. Robust to which axis the wobble is in.

    Note: roll/pitch in the source data are rotation *rates* (deg/s), not
    angles. So this is really the peak-to-peak range of the rate signal,
    which still scales with how violent the orientation change is.
    """
    if len(roll_window) == 0 or len(pitch_window) == 0:
        return np.nan
    roll_range = float(np.ptp(roll_window))
    pitch_range = float(np.ptp(pitch_window))
    return float(np.sqrt(roll_range ** 2 + pitch_range ** 2))


# ---------------------------------------------------------------------------
# Public: per-event metric tables
# ---------------------------------------------------------------------------

def landing_stability(
    jumps_df: pd.DataFrame,
    accel_mag: np.ndarray,
    rot_roll: np.ndarray,
    rot_pitch: np.ndarray,
    post_window_s: float = 1.0,
) -> pd.DataFrame:
    """One row per jump with post-landing stability metrics."""
    rows = []
    n = len(accel_mag)
    has_end_idx = "end_idx" in jumps_df.columns
    has_t_end = "t_end" in jumps_df.columns
    for _, j in jumps_df.iterrows():
        # The landing is approximately at the END of the flight phase
        if has_end_idx:
            landing_idx = int(j["end_idx"])
        elif has_t_end:
            landing_idx = int(j["t_end"] * SAMPLE_HZ)
        else:
            landing_idx = int(j["t_start"] * SAMPLE_HZ)
        start = landing_idx
        end = min(n, landing_idx + int(post_window_s * SAMPLE_HZ))
        mag_w = accel_mag[start:end]
        roll_w = rot_roll[start:end]
        pitch_w = rot_pitch[start:end]
        rows.append({
            "t_landing": j["t_end"] if has_t_end else j["t_start"],
            "height_cm": j["height_cm"],
            "settle_s": _settle_time(mag_w),
            "wobble_rms": _wobble_rms(mag_w),
            "orient_dev": _orientation_deviation(roll_w, pitch_w),
        })
    return pd.DataFrame(rows)


def cod_stability(
    cods_df: pd.DataFrame,
    accel_mag: np.ndarray,
    rot_roll: np.ndarray,
    rot_pitch: np.ndarray,
    post_window_s: float = 0.3,
) -> pd.DataFrame:
    """
    One row per COD with stability metrics in a SHORT window (default 300ms)
    starting just after the cut peak. Long windows are misleading here because
    the player is intentionally accelerating into the new direction — that
    isn't a balance problem, it's the COD itself.
    """
    rows = []
    n = len(accel_mag)
    for _, c in cods_df.iterrows():
        cut_idx = int(c["idx"])
        # Start 100ms after the peak (skip the peak itself), measure for post_window_s
        start = min(n, cut_idx + int(0.1 * SAMPLE_HZ))
        end = min(n, start + int(post_window_s * SAMPLE_HZ))
        rows.append({
            "t_sec": c["t_sec"],
            "direction": c["direction"],
            "lateral_g": c["lateral_g"],
            "settle_s": _settle_time(accel_mag[start:end]),
            "wobble_rms": _wobble_rms(accel_mag[start:end]),
            "orient_dev": _orientation_deviation(rot_roll[start:end], rot_pitch[start:end]),
        })
    return pd.DataFrame(rows)


def shot_balance(
    swings_df: pd.DataFrame,
    accel_mag: np.ndarray,
    accel_side: np.ndarray,
    accel_fwd: np.ndarray,
    rot_roll: np.ndarray,
    rot_pitch: np.ndarray,
    impact_window_s: float = 0.15,
) -> pd.DataFrame:
    """
    Impact-focused balance metrics for swings. Answers: "was she balanced at
    the moment of contact?" — not "was she still afterwards" (in tennis she
    almost certainly isn't, she's chasing the next ball).

    Metrics, measured in a tight ±impact_window_s window around the swing peak:

      lateral_motion_g : mean |a_side| at impact. High = hitting on the run /
                         laterally moving through the shot. Low = planted.
                         This is the biggest balance signal in the data.
      forward_motion_g : mean |a_forward|. High = moving forward (or being
                         pushed back) at contact. Less concerning for balance
                         than lateral motion — hitting through the ball is
                         often *good* mechanics.
      tilt_rate        : RMS of (|roll_rate| + |pitch_rate|) at impact. Reported
                         separately because it doesn't cleanly distinguish
                         FH/BH/serve in practice (all swings rotate the torso).
                         Watch it for outliers ("she really tilted on this one")
                         rather than as a routine balance score.
      planted_score    : weighted combination of lateral and forward motion.
                         Lateral is weighted 2x (it's the main signal),
                         forward 0.5x (less concerning). Tilt is excluded
                         after empirical testing showed it weakened, not
                         strengthened, the FH/BH separation.
                         Formula: 1 / (1 + 2*lateral + 0.5*forward).
                         0–1, higher = more planted.
    """
    rows = []
    n = len(accel_mag)
    half = int(impact_window_s * SAMPLE_HZ)
    for _, s in swings_df.iterrows():
        peak_idx = int(s["idx"])
        lo = max(0, peak_idx - half)
        hi = min(n, peak_idx + half)
        if hi <= lo:
            continue

        lat_motion = float(np.mean(np.abs(accel_side[lo:hi])))
        fwd_motion = float(np.mean(np.abs(accel_fwd[lo:hi])))
        tilt = float(np.sqrt(np.mean(rot_roll[lo:hi] ** 2 + rot_pitch[lo:hi] ** 2)))
        # Weighted v2 formula — separates FH/BH ~32% in validation,
        # vs ~20% for the equal-weight version.
        planted = 1.0 / (1.0 + 2.0 * lat_motion + 0.5 * fwd_motion)

        rows.append({
            "t_sec": s["t_sec"],
            "type": s["type"],
            "lateral_motion_g": lat_motion,
            "forward_motion_g": fwd_motion,
            "tilt_rate": tilt,
            "planted_score": planted,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Public: asymmetry & trends
# ---------------------------------------------------------------------------

def cod_asymmetry(cod_balance: pd.DataFrame) -> dict:
    """
    Compare left vs right CODs. Returns a dict of side means and an asymmetry %.
    Asymmetry % = 100 * |L - R| / mean(L, R). Higher = more imbalance.
    """
    if cod_balance is None or len(cod_balance) == 0:
        return {}
    by_side = cod_balance.groupby("direction")[["wobble_rms", "settle_s", "orient_dev"]].mean()
    result = {"by_side": by_side}
    if {"left", "right"}.issubset(by_side.index):
        L = by_side.loc["left"]
        R = by_side.loc["right"]
        result["asymmetry_pct"] = {
            metric: float(100 * abs(L[metric] - R[metric]) / ((L[metric] + R[metric]) / 2 + 1e-9))
            for metric in ["wobble_rms", "settle_s", "orient_dev"]
        }
    return result


def swing_asymmetry(shot_balance_df: pd.DataFrame) -> dict:
    """Compare forehand vs backhand impact balance."""
    if shot_balance_df is None or len(shot_balance_df) == 0:
        return {}
    cols = ["lateral_motion_g", "tilt_rate", "planted_score"]
    by_type = shot_balance_df.groupby("type")[cols].mean()
    result = {"by_type": by_type}
    if {"forehand", "backhand"}.issubset(by_type.index):
        F = by_type.loc["forehand"]
        B = by_type.loc["backhand"]
        result["fh_bh_asymmetry_pct"] = {
            metric: float(100 * abs(F[metric] - B[metric]) / ((F[metric] + B[metric]) / 2 + 1e-9))
            for metric in cols
        }
    return result


def session_trend(metric_df: pd.DataFrame, time_col: str, value_col: str, n_bins: int = 6) -> pd.DataFrame:
    """
    Split the session into N equal time bins and report mean of value_col per bin.
    Used to spot fatigue trends (e.g. wobble increasing in the last third).
    """
    if metric_df is None or len(metric_df) == 0:
        return pd.DataFrame()
    df = metric_df.dropna(subset=[time_col, value_col]).copy()
    if len(df) == 0:
        return pd.DataFrame()
    df["bin"] = pd.cut(df[time_col], bins=n_bins, labels=False)
    summary = df.groupby("bin")[value_col].agg(["mean", "count"]).reset_index()
    # Add the bin midpoint in seconds for plotting
    t_min, t_max = df[time_col].min(), df[time_col].max()
    bin_width = (t_max - t_min) / n_bins
    summary["t_midpoint_s"] = t_min + (summary["bin"] + 0.5) * bin_width
    return summary
