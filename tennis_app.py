"""
Tennis IMU Session Analyser
Reads Catapult OpenField IMU export (100 Hz) and detects:
  - Jumps (with estimated height from airtime)
  - Changes of direction
  - Forehands, backhands, serves (swing classification)

Run: streamlit run tennis_app.py
"""

import io
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import find_peaks

from openfield_client import OpenFieldClient, OpenFieldError, REGION_BASE_URLS
from sportscode_export import build_events_dataframe, build_sportscode_xml
from balance import (
    landing_stability, cod_stability, shot_balance,
    cod_asymmetry, swing_asymmetry, session_trend,
)
from court_view import (
    auto_detect_court, transform_points, make_court_figure,
    positions_for_events, add_heatmap, COURT_LENGTH, COURT_WIDTH_DOUBLES,
)

# -----------------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Tennis IMU Analyser",
    page_icon="🎾",
    layout="wide",
)

st.title("🎾 Tennis IMU Session Analyser")
st.caption("Catapult OpenField 100 Hz export — jumps, changes of direction, and swing classification")

# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_catapult_csv(file_bytes: bytes) -> tuple[pd.DataFrame, dict]:
    """Parse a Catapult OpenField CSV. Returns (dataframe, metadata)."""
    text = file_bytes.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()

    # Header lines begin with '#'
    meta = {}
    header_rows = 0
    for line in lines:
        if line.startswith("#"):
            header_rows += 1
            # Strip leading '#' and trailing commas, then split on first ':'
            clean = line.lstrip("#").rstrip(",").strip()
            if ":" in clean:
                k, v = clean.split(":", 1)
                meta[k.strip()] = v.strip()
        else:
            break

    df = pd.read_csv(io.StringIO(text), skiprows=header_rows)
    # Drop rows where the main signal is NaN (idle / dropped packets)
    df = df.dropna(subset=["Acceleration Magnitude"]).reset_index(drop=True)
    # Add a time-in-seconds column for plotting
    df["t_sec"] = df["Ticks"] / 100.0
    return df, meta


def parse_reference_time(meta: dict) -> datetime | None:
    """Pull the session start time out of the metadata header so we can align with GPS UTC timestamps.

    The Catapult header looks like: 'Reference time : 16/10/2025 9:25:10 PM UTC'
    """
    raw = meta.get("Reference time", "").strip()
    if not raw:
        return None
    # Strip trailing 'UTC' if present and parse the rest
    cleaned = raw.replace(" UTC", "").strip()
    for fmt in ("%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


uploaded = st.file_uploader("Upload your OpenField CSV", type=["csv"])

if uploaded is None:
    st.info("Upload a Catapult OpenField IMU CSV to begin. Expected sample rate: 100 Hz.")
    st.stop()

df, meta = load_catapult_csv(uploaded.read())
session_start_utc = parse_reference_time(meta)

# -----------------------------------------------------------------------------
# Session overview
# -----------------------------------------------------------------------------
SAMPLE_HZ = 100
duration_sec = len(df) / SAMPLE_HZ

with st.expander("Session metadata", expanded=False):
    cols = st.columns(2)
    for i, (k, v) in enumerate(meta.items()):
        cols[i % 2].markdown(f"**{k}**  \n{v}")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Samples", f"{len(df):,}")
col2.metric("Duration", f"{duration_sec/60:.1f} min")
col3.metric("Sample rate", f"{SAMPLE_HZ} Hz")
col4.metric("Max accel", f"{df['Acceleration Magnitude'].max():.1f} g")

# -----------------------------------------------------------------------------
# Sidebar controls
# -----------------------------------------------------------------------------
st.sidebar.header("⚙️ Detection settings")

st.sidebar.subheader("Player")
handedness = st.sidebar.radio("Handedness", ["Right-handed", "Left-handed"], index=0)
is_righty = handedness == "Right-handed"

st.sidebar.subheader("Jumps")
jump_flight_thresh = st.sidebar.slider(
    "Flight-phase accel threshold (g)", 0.1, 0.8, 0.4, 0.05,
    help="Total accel below this counts as 'in the air'. Lower = stricter.",
)
jump_min_flight_ms = st.sidebar.slider(
    "Minimum flight duration (ms)", 80, 400, 120, 10,
    help="Shorter than this is treated as noise, not a real jump.",
)
jump_landing_thresh = st.sidebar.slider(
    "Landing impact threshold (g)", 1.5, 5.0, 2.0, 0.1,
    help="Required accel spike after the flight phase confirms a landing.",
)

st.sidebar.subheader("Changes of direction")
cod_lateral_thresh = st.sidebar.slider(
    "Lateral accel threshold (g)", 0.8, 4.0, 1.5, 0.1,
)
cod_yaw_thresh = st.sidebar.slider(
    "Yaw rate threshold (deg/s)", 100, 600, 250, 10,
)
cod_refractory_ms = st.sidebar.slider(
    "Min gap between CODs (ms)", 200, 1500, 500, 50,
)

st.sidebar.subheader("Swings")
swing_yaw_thresh = st.sidebar.slider(
    "Swing yaw rate threshold (deg/s)", 200, 1000, 400, 25,
    help="Peak torso rotation rate that defines a swing candidate.",
)
swing_refractory_ms = st.sidebar.slider(
    "Min gap between swings (ms)", 300, 2000, 800, 50,
)
serve_pitch_thresh = st.sidebar.slider(
    "Serve pitch-up threshold (deg/s)", 100, 600, 250, 10,
    help="Serves involve a big upward pitch rotation; that's how we separate them from forehands.",
)
serve_vertical_g = st.sidebar.slider(
    "Serve vertical accel threshold (g)", 0.5, 3.0, 1.2, 0.1,
)
serve_max_pre_motion = st.sidebar.slider(
    "Max pre-event motion to count as serve (g)", 0.05, 0.50, 0.20, 0.01,
    help="A real serve starts from a near-stationary stance. We measure mean |a-1g| "
         "in the 1.5s before the swing — if it exceeds this threshold, the shot is "
         "classified as an 'overhead' (in-rally smash) rather than a serve. "
         "0.05–0.10 = standing still; 0.20+ = actively moving.",
)

# -----------------------------------------------------------------------------
# Signal extraction
# -----------------------------------------------------------------------------
accel_mag = df["Acceleration Magnitude"].to_numpy()
accel_fwd = df["Acceleration.forward"].to_numpy()
accel_side = df["Acceleration.side"].to_numpy()
accel_up = df["Acceleration.up"].to_numpy()
rot_roll = df["Rotation.roll"].to_numpy()
rot_pitch = df["Rotation.pitch"].to_numpy()
rot_yaw = df["Rotation.yaw"].to_numpy()
t_sec = df["t_sec"].to_numpy()

# -----------------------------------------------------------------------------
# Jump detection
# -----------------------------------------------------------------------------
def detect_jumps(mag, accel_up, t, flight_thresh, min_flight_samples, landing_thresh):
    """
    Find airborne segments (low total accel) bounded by impacts.
    Estimate jump height from airtime: h = g * t^2 / 8 (assumes symmetric flight).
    """
    in_air = mag < flight_thresh
    # Group contiguous airborne runs
    jumps = []
    n = len(in_air)
    i = 0
    while i < n:
        if in_air[i]:
            j = i
            while j < n and in_air[j]:
                j += 1
            flight_len = j - i
            if flight_len >= min_flight_samples:
                # Confirm landing: look for accel spike in the next 30 samples
                end_idx = min(j + 30, n)
                if end_idx > j and mag[j:end_idx].max() >= landing_thresh:
                    flight_time = flight_len / SAMPLE_HZ
                    # h = g * t^2 / 8 (g = 9.81, t = total airtime)
                    height_m = 9.81 * flight_time**2 / 8
                    jumps.append({
                        "start_idx": i,
                        "end_idx": j,
                        "t_start": t[i],
                        "t_end": t[j-1],
                        "flight_ms": flight_time * 1000,
                        "height_cm": height_m * 100,
                    })
            i = j
        else:
            i += 1
    return pd.DataFrame(jumps)


min_flight_samples = int(jump_min_flight_ms / 1000 * SAMPLE_HZ)
jumps_df = detect_jumps(
    accel_mag, accel_up, t_sec, jump_flight_thresh, min_flight_samples, jump_landing_thresh
)

# -----------------------------------------------------------------------------
# Change-of-direction detection
# -----------------------------------------------------------------------------
def detect_cods(accel_side, rot_yaw, t, lateral_thresh, yaw_thresh, refractory_samples):
    """
    A COD = high lateral acceleration coincident with high yaw rotation rate.
    """
    score = np.abs(accel_side) * (np.abs(rot_yaw) / 100.0)
    # Need BOTH thresholds met
    candidate = (np.abs(accel_side) > lateral_thresh) & (np.abs(rot_yaw) > yaw_thresh)
    peaks, _ = find_peaks(score * candidate, distance=refractory_samples)
    cods = pd.DataFrame({
        "idx": peaks,
        "t_sec": t[peaks],
        "lateral_g": accel_side[peaks],
        "yaw_dps": rot_yaw[peaks],
        "direction": np.where(accel_side[peaks] > 0, "right", "left"),
    })
    return cods


cod_refractory_samples = int(cod_refractory_ms / 1000 * SAMPLE_HZ)
cods_df = detect_cods(
    accel_side, rot_yaw, t_sec, cod_lateral_thresh, cod_yaw_thresh, cod_refractory_samples
)

# -----------------------------------------------------------------------------
# Swing detection & classification
# -----------------------------------------------------------------------------
def detect_swings(
    rot_yaw, rot_pitch, accel_up, accel_mag, t,
    yaw_thresh, refractory_samples,
    serve_pitch_thresh, serve_vertical_g, is_righty,
    serve_max_pre_motion_g=0.20,
):
    """
    Swings show up as big torso-rotation peaks (yaw rate).
    Sign of yaw separates forehand vs backhand (depends on handedness).

    Overhead-style swings (serve, smash, overhead forehand) share a strong
    upward pitch + vertical acceleration signature. We separate true serves
    from in-rally overheads by looking at the 1.5s of motion *before* the
    swing — a real serve starts from a near-stationary stance (toss, load).
    If the player was already moving (chasing an overhead in a rally), it
    gets the 'overhead' label instead.
    """
    abs_yaw = np.abs(rot_yaw)
    peaks, _ = find_peaks(abs_yaw, height=yaw_thresh, distance=refractory_samples)

    rows = []
    window = 50  # +/- 0.5 s around the peak to evaluate context
    pre_window = 150  # 1.5 s before the peak for stationarity check
    n = len(rot_yaw)

    for p in peaks:
        lo = max(0, p - window)
        hi = min(n, p + window)
        peak_yaw = rot_yaw[p]
        max_pitch = rot_pitch[lo:hi].max()
        max_up = accel_up[lo:hi].max()
        max_mag = accel_mag[lo:hi].max()

        # Pre-event activity: mean |a - 1g| in the 1.5s before the peak.
        # ~0.05–0.10 = standing still; 0.20+ = actively moving.
        pre_lo = max(0, p - pre_window)
        pre_activity = float(np.mean(np.abs(accel_mag[pre_lo:p] - 1.0))) if p > pre_lo else 0.0

        # Overhead-style signature (high pitch up + vertical accel)
        is_overhead_motion = (max_pitch > serve_pitch_thresh) and (max_up > serve_vertical_g)

        if is_overhead_motion:
            # Stationary before the shot → true serve; moving → overhead in a rally
            swing_type = "serve" if pre_activity <= serve_max_pre_motion_g else "overhead"
        else:
            # Forehand vs backhand based on yaw sign
            if is_righty:
                swing_type = "forehand" if peak_yaw > 0 else "backhand"
            else:
                swing_type = "backhand" if peak_yaw > 0 else "forehand"

        rows.append({
            "idx": p,
            "t_sec": t[p],
            "yaw_dps": peak_yaw,
            "max_pitch_dps": max_pitch,
            "max_up_g": max_up,
            "peak_mag_g": max_mag,
            "pre_activity_g": pre_activity,
            "type": swing_type,
        })

    return pd.DataFrame(rows)


swing_refractory_samples = int(swing_refractory_ms / 1000 * SAMPLE_HZ)
swings_df = detect_swings(
    rot_yaw, rot_pitch, accel_up, accel_mag, t_sec,
    swing_yaw_thresh, swing_refractory_samples,
    serve_pitch_thresh, serve_vertical_g, is_righty,
    serve_max_pre_motion_g=serve_max_pre_motion,
)

# -----------------------------------------------------------------------------
# Summary metrics
# -----------------------------------------------------------------------------
st.subheader("📊 Summary")

n_jumps = len(jumps_df)
n_cods = len(cods_df)
n_fh = int((swings_df["type"] == "forehand").sum()) if len(swings_df) else 0
n_bh = int((swings_df["type"] == "backhand").sum()) if len(swings_df) else 0
n_serves = int((swings_df["type"] == "serve").sum()) if len(swings_df) else 0
n_overheads = int((swings_df["type"] == "overhead").sum()) if len(swings_df) else 0

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Jumps", n_jumps,
          help=f"Max height: {jumps_df['height_cm'].max():.0f} cm" if n_jumps else None)
m2.metric("Changes of direction", n_cods)
m3.metric("Forehands", n_fh)
m4.metric("Backhands", n_bh)
m5.metric("Serves", n_serves,
          help="Overhead-style shots hit from a near-stationary stance.")
m6.metric("Overheads", n_overheads,
          help="Overhead-style shots hit while moving (smashes / in-rally overheads).")

if n_jumps:
    j1, j2, j3 = st.columns(3)
    j1.metric("Avg jump height", f"{jumps_df['height_cm'].mean():.0f} cm")
    j2.metric("Max jump height", f"{jumps_df['height_cm'].max():.0f} cm")
    j3.metric("Avg airtime", f"{jumps_df['flight_ms'].mean():.0f} ms")

# -----------------------------------------------------------------------------
# Timeline plot
# -----------------------------------------------------------------------------
st.subheader("📈 Session timeline")

# Downsample for plotting so the browser doesn't choke
plot_stride = max(1, len(df) // 20000)
t_plot = t_sec[::plot_stride]

fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True,
    subplot_titles=("Acceleration magnitude (g)", "Lateral acceleration (g)", "Yaw rotation rate (deg/s)"),
    vertical_spacing=0.08,
)

fig.add_trace(go.Scatter(x=t_plot, y=accel_mag[::plot_stride], mode="lines",
                         line=dict(width=0.8, color="#4a5568"), name="|a|"), row=1, col=1)
fig.add_trace(go.Scatter(x=t_plot, y=accel_side[::plot_stride], mode="lines",
                         line=dict(width=0.8, color="#3182ce"), name="a_side"), row=2, col=1)
fig.add_trace(go.Scatter(x=t_plot, y=rot_yaw[::plot_stride], mode="lines",
                         line=dict(width=0.8, color="#805ad5"), name="yaw rate"), row=3, col=1)

# Overlay event markers
if n_jumps:
    fig.add_trace(go.Scatter(
        x=jumps_df["t_start"], y=[accel_mag.max()*0.9]*n_jumps,
        mode="markers", marker=dict(symbol="triangle-up", size=10, color="#38a169"),
        name="Jumps", hovertext=[f"{h:.0f} cm" for h in jumps_df["height_cm"]],
    ), row=1, col=1)

if n_cods:
    fig.add_trace(go.Scatter(
        x=cods_df["t_sec"], y=cods_df["lateral_g"],
        mode="markers", marker=dict(symbol="diamond", size=8, color="#e53e3e"),
        name="CODs",
    ), row=2, col=1)

if len(swings_df):
    color_map = {"forehand": "#dd6b20", "backhand": "#319795", "serve": "#d53f8c", "overhead": "#6b46c1"}
    for swing_type, color in color_map.items():
        sub = swings_df[swings_df["type"] == swing_type]
        if len(sub):
            fig.add_trace(go.Scatter(
                x=sub["t_sec"], y=sub["yaw_dps"],
                mode="markers", marker=dict(size=8, color=color),
                name=swing_type.capitalize(),
            ), row=3, col=1)

fig.update_layout(height=700, showlegend=True, hovermode="x unified",
                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
fig.update_xaxes(title_text="Time (s)", row=3, col=1)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# Detailed tables
# -----------------------------------------------------------------------------
st.subheader("🔍 Event details")

tab1, tab2, tab3 = st.tabs(["Jumps", "Changes of direction", "Swings"])

with tab1:
    if n_jumps:
        display = jumps_df[["t_start", "flight_ms", "height_cm"]].copy()
        display.columns = ["Time (s)", "Airtime (ms)", "Height (cm)"]
        display = display.round(1)
        st.dataframe(display, use_container_width=True, height=300)
        st.download_button(
            "Download jumps as CSV",
            jumps_df.to_csv(index=False).encode(),
            "jumps.csv", "text/csv",
        )
    else:
        st.info("No jumps detected with current thresholds. Try loosening the flight-phase threshold.")

with tab2:
    if n_cods:
        display = cods_df[["t_sec", "lateral_g", "yaw_dps", "direction"]].copy()
        display.columns = ["Time (s)", "Lateral g", "Yaw rate (deg/s)", "Direction"]
        display = display.round(2)
        st.dataframe(display, use_container_width=True, height=300)
        st.download_button(
            "Download CODs as CSV",
            cods_df.to_csv(index=False).encode(),
            "changes_of_direction.csv", "text/csv",
        )
    else:
        st.info("No CODs detected with current thresholds.")

with tab3:
    if len(swings_df):
        display = swings_df[["t_sec", "type", "yaw_dps", "max_pitch_dps", "peak_mag_g"]].copy()
        display.columns = ["Time (s)", "Type", "Yaw rate (deg/s)", "Max pitch (deg/s)", "Peak |a| (g)"]
        display = display.round(2)
        st.dataframe(display, use_container_width=True, height=400)
        st.download_button(
            "Download swings as CSV",
            swings_df.to_csv(index=False).encode(),
            "swings.csv", "text/csv",
        )
    else:
        st.info("No swings detected with current thresholds. Try lowering the yaw rate threshold.")

# -----------------------------------------------------------------------------
# Speed from OpenField Cloud (GPS)
# -----------------------------------------------------------------------------
st.subheader("🛰️ Approach & recovery speed (from OpenField Cloud GPS)")

if session_start_utc is None:
    st.warning("Couldn't parse the 'Reference time' from the file header, so GPS alignment isn't possible "
               "for this session. The metadata expander above shows what was parsed.")
else:
    session_end_utc = session_start_utc + pd.Timedelta(seconds=duration_sec)
    st.caption(
        f"Session window (UTC): **{session_start_utc:%Y-%m-%d %H:%M:%S}** → "
        f"**{session_end_utc:%H:%M:%S}**. Pull 10 Hz GPS for this session to attach "
        "approach and recovery speeds to each detected swing."
    )

    with st.expander("Connect to OpenField Cloud", expanded=False):
        c1, c2 = st.columns([2, 1])
        token_input = c1.text_input(
            "API token",
            type="password",
            help="Generated in OpenField Cloud → Settings → API Tokens. "
                 "Treat it like a password. Not stored or logged.",
            key="of_token",
        )
        region = c2.selectbox("Region", list(REGION_BASE_URLS.keys()), index=0, key="of_region")

        # Step 1 — list activities, filtered to the day of the session
        if st.button("List activities for this day", disabled=not token_input):
            try:
                client = OpenFieldClient(token=token_input, region=region)
                day_start = int((session_start_utc - pd.Timedelta(hours=6)).timestamp())
                day_end = int((session_start_utc + pd.Timedelta(hours=18)).timestamp())
                activities = client.list_activities(start_time=day_start, end_time=day_end)
                st.session_state["of_activities"] = activities
                st.session_state["of_token_ok"] = token_input
                st.session_state["of_region_ok"] = region
                if activities.empty:
                    st.warning("No activities returned for that day. Try widening the date filter, "
                               "or check the region.")
                else:
                    st.success(f"Found {len(activities)} activity/activities.")
            except OpenFieldError as e:
                st.error(str(e))

        # Step 2 — pick one and pull sensor data
        acts = st.session_state.get("of_activities")
        if acts is not None and not acts.empty:
            acts_display = acts.copy()
            acts_display["label"] = (
                acts_display["start_dt"].dt.strftime("%H:%M") + "  ·  "
                + acts_display["name"].fillna("(unnamed)") + "  ·  "
                + acts_display["athlete_count"].astype(str) + " athletes"
            )
            selected_label = st.selectbox("Activity", acts_display["label"].tolist(), key="of_act_pick")
            selected_row = acts_display[acts_display["label"] == selected_label].iloc[0]
            activity_id = selected_row["id"]

            if st.button("Load athletes in this activity"):
                try:
                    client = OpenFieldClient(
                        token=st.session_state["of_token_ok"],
                        region=st.session_state["of_region_ok"],
                    )
                    athletes = client.list_athletes_in_activity(activity_id)
                    st.session_state["of_athletes"] = athletes
                    if athletes.empty:
                        st.warning("No athletes found in this activity.")
                except OpenFieldError as e:
                    st.error(str(e))

            athletes = st.session_state.get("of_athletes")
            if athletes is not None and not athletes.empty:
                athletes_display = athletes.copy()
                athletes_display["label"] = (
                    athletes_display["first_name"].fillna("") + " "
                    + athletes_display["last_name"].fillna("")
                    + athletes_display["jersey"].apply(lambda j: f" (#{j})" if j else "")
                )
                athlete_label = st.selectbox("Athlete", athletes_display["label"].tolist(), key="of_ath_pick")
                athlete_row = athletes_display[athletes_display["label"] == athlete_label].iloc[0]
                athlete_id = athlete_row["id"]

                if st.button("Pull 10 Hz GPS for this athlete", type="primary"):
                    try:
                        client = OpenFieldClient(
                            token=st.session_state["of_token_ok"],
                            region=st.session_state["of_region_ok"],
                        )
                        with st.spinner("Downloading 10 Hz sensor data… (can take 30–60 s)"):
                            gps = client.get_sensor_data(activity_id, athlete_id)
                        st.session_state["gps_df"] = gps
                        st.success(f"Loaded {len(gps):,} GPS samples ({len(gps)/10/60:.1f} min at 10 Hz).")
                    except OpenFieldError as e:
                        st.error(str(e))

    # If we have GPS data, attach speeds to swings
    gps_df = st.session_state.get("gps_df")
    if gps_df is not None and len(gps_df) and len(swings_df):
        # Build a time index for GPS data in seconds-from-session-start
        gps_t_offset = (gps_df["ts"] - pd.Timestamp(session_start_utc)).dt.total_seconds().to_numpy()
        gps_v = gps_df["v"].to_numpy()

        # Diagnostic: GPS time window vs IMU session window
        gps_start_s = float(gps_t_offset.min())
        gps_end_s = float(gps_t_offset.max())
        imu_end_s = duration_sec
        d1, d2, d3 = st.columns(3)
        d1.metric("IMU session", f"0 → {imu_end_s/60:.0f} min")
        d2.metric("GPS coverage", f"{gps_start_s/60:.0f} → {gps_end_s/60:.0f} min")
        coverage_pct = max(0.0, (min(gps_end_s, imu_end_s) - max(gps_start_s, 0)) / imu_end_s * 100)
        d3.metric("GPS covers", f"{coverage_pct:.0f}% of IMU")

        if gps_start_s > 30 or gps_end_s < imu_end_s - 30:
            st.info(
                "The GPS activity doesn't cover the full IMU recording. Events outside "
                "the GPS window will have blank approach/recovery speeds. If most events "
                "are missing speeds, the OpenField activity may be trimmed shorter than "
                "the IMU file — check the activity's start/end times in OpenField."
            )

        # For each swing, look up max velocity in a window before and after
        approach_window_s = st.slider("Approach window before swing (s)", 0.5, 3.0, 1.5, 0.1,
                                       key="approach_window")
        recovery_window_s = st.slider("Recovery window after swing (s)", 0.5, 3.0, 1.5, 0.1,
                                       key="recovery_window")

        approach_speeds = []
        recovery_speeds = []
        in_gps_window = []
        for t in swings_df["t_sec"].to_numpy():
            # Track whether this event even falls within GPS coverage
            within = (t >= gps_start_s) and (t <= gps_end_s)
            in_gps_window.append(within)
            pre_mask = (gps_t_offset >= t - approach_window_s) & (gps_t_offset < t)
            post_mask = (gps_t_offset > t) & (gps_t_offset <= t + recovery_window_s)
            approach_speeds.append(gps_v[pre_mask].max() if pre_mask.any() else np.nan)
            recovery_speeds.append(gps_v[post_mask].max() if post_mask.any() else np.nan)

        swings_with_speed = swings_df.copy()
        swings_with_speed["approach_mps"] = approach_speeds
        swings_with_speed["recovery_mps"] = recovery_speeds
        swings_with_speed["approach_kph"] = swings_with_speed["approach_mps"] * 3.6
        swings_with_speed["recovery_kph"] = swings_with_speed["recovery_mps"] * 3.6
        swings_with_speed["in_gps_window"] = in_gps_window

        # Coverage breakdown so the user can see why some are missing
        n_total = len(swings_with_speed)
        n_outside = int((~swings_with_speed["in_gps_window"]).sum())
        n_inside = n_total - n_outside
        n_with_speed = int(
            (swings_with_speed["approach_mps"].notna() &
             swings_with_speed["recovery_mps"].notna()).sum()
        )
        n_in_no_speed = n_inside - n_with_speed

        st.markdown(
            f"**Coverage:** {n_with_speed} of {n_total} swings have full approach + recovery speeds. "
            f"{n_outside} were outside the GPS time window; {max(0, n_in_no_speed)} were inside the "
            "GPS window but had no GPS samples in the approach/recovery sub-window (sensor dropout)."
        )

        # Summary by swing type
        valid = swings_with_speed.dropna(subset=["approach_mps", "recovery_mps"])
        if len(valid):
            st.markdown("**Average speeds by swing type (km/h)**")
            summary = (
                valid.groupby("type")
                .agg(
                    n=("type", "size"),
                    avg_approach=("approach_kph", "mean"),
                    max_approach=("approach_kph", "max"),
                    avg_recovery=("recovery_kph", "mean"),
                    max_recovery=("recovery_kph", "max"),
                )
                .round(1)
            )
            st.dataframe(summary, use_container_width=True)

            # --- Speed visualisations ------------------------------------------
            colour_map = {"forehand": "#dd6b20", "backhand": "#319795", "serve": "#d53f8c", "overhead": "#6b46c1"}

            viz_tab1, viz_tab2, viz_tab3 = st.tabs([
                "Approach vs Recovery (scatter)", "Distribution by shot type", "Speed timeline"
            ])

            with viz_tab1:
                st.caption(
                    "Each point is one swing. **Below the diagonal** = lost speed during the shot "
                    "(typical — player slows to hit). **Above** = gained speed (recovery-on-the-run). "
                    "Tight cluster = consistent footwork; scattered = mixed quality."
                )
                scat = go.Figure()
                # Reference diagonal: approach == recovery
                max_v = max(valid["approach_kph"].max(), valid["recovery_kph"].max()) * 1.1
                scat.add_trace(go.Scatter(
                    x=[0, max_v], y=[0, max_v], mode="lines",
                    line=dict(color="rgba(120,120,120,0.4)", dash="dash"),
                    name="approach = recovery", hoverinfo="skip",
                ))
                for swing_type, colour in colour_map.items():
                    sub = valid[valid["type"] == swing_type]
                    if len(sub):
                        scat.add_trace(go.Scatter(
                            x=sub["approach_kph"], y=sub["recovery_kph"],
                            mode="markers", name=swing_type.capitalize(),
                            marker=dict(size=8, color=colour, opacity=0.7,
                                        line=dict(width=0.5, color="white")),
                            text=[f"t={t:.0f}s" for t in sub["t_sec"]],
                            hovertemplate="%{text}<br>Approach: %{x:.1f} km/h"
                                          "<br>Recovery: %{y:.1f} km/h<extra>%{fullData.name}</extra>",
                        ))
                scat.update_layout(
                    xaxis_title="Approach speed (km/h)",
                    yaxis_title="Recovery speed (km/h)",
                    height=480,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                scat.update_xaxes(range=[0, max_v])
                scat.update_yaxes(range=[0, max_v])
                st.plotly_chart(scat, use_container_width=True)

            with viz_tab2:
                st.caption(
                    "Distribution of approach and recovery speeds per shot type. "
                    "Boxes show the middle 50%; whiskers extend to 1.5×IQR."
                )
                box = go.Figure()
                for swing_type, colour in colour_map.items():
                    sub = valid[valid["type"] == swing_type]
                    if len(sub):
                        box.add_trace(go.Box(
                            y=sub["approach_kph"], name=f"{swing_type.capitalize()} – in",
                            marker_color=colour, boxmean=True,
                        ))
                        box.add_trace(go.Box(
                            y=sub["recovery_kph"], name=f"{swing_type.capitalize()} – out",
                            marker_color=colour, opacity=0.55, boxmean=True,
                        ))
                box.update_layout(
                    yaxis_title="Speed (km/h)",
                    height=440,
                    showlegend=True,
                )
                st.plotly_chart(box, use_container_width=True)

            with viz_tab3:
                st.caption(
                    "Speed in/out across the session. Look for trends — drops in approach speed "
                    "late in the session can indicate fatigue."
                )
                tl = go.Figure()
                for swing_type, colour in colour_map.items():
                    sub = valid[valid["type"] == swing_type]
                    if len(sub):
                        tl.add_trace(go.Scatter(
                            x=sub["t_sec"] / 60, y=sub["approach_kph"],
                            mode="markers", name=f"{swing_type.capitalize()} – in",
                            marker=dict(size=6, color=colour, symbol="triangle-up"),
                        ))
                        tl.add_trace(go.Scatter(
                            x=sub["t_sec"] / 60, y=sub["recovery_kph"],
                            mode="markers", name=f"{swing_type.capitalize()} – out",
                            marker=dict(size=6, color=colour, symbol="triangle-down", opacity=0.55),
                        ))

                # Rolling means (overall approach and recovery)
                sorted_valid = valid.sort_values("t_sec")
                if len(sorted_valid) > 20:
                    window = max(10, len(sorted_valid) // 20)
                    roll_in = sorted_valid["approach_kph"].rolling(window, min_periods=5).mean()
                    roll_out = sorted_valid["recovery_kph"].rolling(window, min_periods=5).mean()
                    tl.add_trace(go.Scatter(
                        x=sorted_valid["t_sec"] / 60, y=roll_in,
                        mode="lines", name=f"Rolling avg approach ({window})",
                        line=dict(color="#2d3748", width=2.5),
                    ))
                    tl.add_trace(go.Scatter(
                        x=sorted_valid["t_sec"] / 60, y=roll_out,
                        mode="lines", name=f"Rolling avg recovery ({window})",
                        line=dict(color="#2d3748", width=2.5, dash="dot"),
                    ))

                tl.update_layout(
                    xaxis_title="Session time (min)",
                    yaxis_title="Speed (km/h)",
                    height=480,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(tl, use_container_width=True)

            st.markdown("**Per-swing detail**")
            detail = swings_with_speed[
                ["t_sec", "type", "approach_kph", "recovery_kph", "yaw_dps", "peak_mag_g"]
            ].copy().round(2)
            detail.columns = ["Time (s)", "Type", "Approach (km/h)", "Recovery (km/h)",
                              "Yaw (deg/s)", "Peak |a| (g)"]
            st.dataframe(detail, use_container_width=True, height=400)

            st.download_button(
                "Download swings with speeds as CSV",
                swings_with_speed.to_csv(index=False).encode(),
                "swings_with_speed.csv", "text/csv",
            )
        else:
            st.warning("GPS data is loaded but no swings overlap with the GPS time window. "
                       "Check that the activity matches this IMU file.")
    elif gps_df is not None and not len(swings_df):
        st.info("GPS data loaded, but no swings have been detected yet. Adjust swing thresholds in the sidebar.")


# -----------------------------------------------------------------------------
# Court view (requires GPS data with lat/long)
# -----------------------------------------------------------------------------
gps_df = st.session_state.get("gps_df")
if gps_df is not None and "lat" in gps_df.columns and "long" in gps_df.columns:
    st.subheader("🎾 Court view")
    st.caption(
        "GPS positions mapped onto a standard tennis court. **GPS accuracy is "
        "2–5 m at this scale** — treat individual dots as approximate and "
        "look for cluster patterns. Court orientation is auto-detected from "
        "the session's movement."
    )

    try:
        court = auto_detect_court(gps_df["lat"].to_numpy(), gps_df["long"].to_numpy())
    except ValueError as e:
        st.warning(f"Couldn't auto-detect the court from this session: {e}")
        court = None

    if court is not None:
        # Diagnostic info: did the detection look sensible?
        c_d1, c_d2, c_d3 = st.columns(3)
        c_d1.metric("Detected long axis", f"{court['extent_long']:.1f} m",
                    help="Should be ≈ 21–24 m for a singles session that covered the full court.")
        c_d2.metric("Detected short axis", f"{court['extent_short']:.1f} m",
                    help="Should be ≈ 8–11 m. Larger than this suggests movement off-court too.")
        c_d3.metric("Court rotation", f"{np.rad2deg(court['rotation_rad']):.0f}°",
                    help="Bearing of the long axis from north (informational).")

        if court["extent_long"] < 15 or court["extent_short"] > 20:
            st.warning(
                "The detected court shape doesn't look quite right. The session may have "
                "included a lot of off-court movement, or two courts. The plot below is "
                "still drawn, but treat positions with caution."
            )

        flip = st.checkbox(
            "Flip court (rotate 180°)",
            value=False,
            help="Auto-detection can't tell which baseline is which. Toggle this if the player's "
                 "side appears upside-down.",
        )

        # Compute event positions by averaging GPS samples around each event time
        gps_t_offset = (gps_df["ts"] - pd.Timestamp(session_start_utc)).dt.total_seconds().to_numpy()
        gps_lat = gps_df["lat"].to_numpy()
        gps_lon = gps_df["long"].to_numpy()

        court_tab1, court_tab2, court_tab3 = st.tabs([
            "Changes of direction", "Swings", "Heatmap (time on court)",
        ])

        # ---------------- CODs ----------------
        with court_tab1:
            if len(cods_df):
                cod_positions = positions_for_events(
                    cods_df["t_sec"].to_numpy(), gps_t_offset, gps_lat, gps_lon, window_s=0.5,
                )
                cx, cy = transform_points(
                    cod_positions["lat"].to_numpy(),
                    cod_positions["long"].to_numpy(),
                    court, flip=flip,
                )
                # Drop CODs that couldn't be positioned
                valid_pos = np.isfinite(cx) & np.isfinite(cy)
                cx, cy = cx[valid_pos], cy[valid_pos]
                cods_valid = cods_df[valid_pos].reset_index(drop=True)

                st.markdown(f"**{valid_pos.sum()} of {len(cods_df)} CODs** "
                            "could be positioned on the court (rest had no GPS coverage).")

                if len(cx):
                    fig = make_court_figure(title="Changes of direction")
                    # Dot per COD, sized by lateral_g, coloured by direction
                    severity = np.abs(cods_valid["lateral_g"].to_numpy())
                    sizes = 6 + 18 * (severity - severity.min()) / max(np.ptp(severity), 0.1)
                    for dir_name, colour in [("left", "#3182ce"), ("right", "#e53e3e")]:
                        m = (cods_valid["direction"] == dir_name).to_numpy()
                        if m.any():
                            fig.add_trace(go.Scatter(
                                x=cx[m], y=cy[m],
                                mode="markers", name=f"COD {dir_name}",
                                marker=dict(size=sizes[m], color=colour, opacity=0.65,
                                            line=dict(width=0.5, color="white")),
                                hovertext=[
                                    f"t={t:.0f}s · {abs(g):.2f}g · yaw {yaw:.0f}°/s"
                                    for t, g, yaw in zip(
                                        cods_valid["t_sec"][m], cods_valid["lateral_g"][m],
                                        cods_valid["yaw_dps"][m],
                                    )
                                ],
                                hoverinfo="text",
                            ))
                    # Direction arrows for the strongest 50 CODs
                    top = np.argsort(severity)[-min(50, len(severity)):]
                    arrow_len = 1.5
                    yaw_signs = np.sign(cods_valid["yaw_dps"].to_numpy())
                    for i in top:
                        # Arrow points in lateral direction of the cut
                        dx = arrow_len * np.sign(cods_valid["lateral_g"].iloc[i])
                        if flip:
                            dx = -dx
                        fig.add_annotation(
                            x=cx[i] + dx, y=cy[i],
                            ax=cx[i], ay=cy[i],
                            xref="x", yref="y", axref="x", ayref="y",
                            arrowhead=2, arrowsize=1.2, arrowwidth=1.5,
                            arrowcolor="rgba(255,255,255,0.7)", showarrow=True,
                            text="",
                        )
                    fig.update_layout(legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.01,
                                                  bgcolor="rgba(255,255,255,0.8)"))
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No CODs could be positioned. GPS coverage may not overlap with the IMU events.")
            else:
                st.info("No CODs detected yet.")

        # ---------------- Swings ----------------
        with court_tab2:
            if len(swings_df):
                swing_positions = positions_for_events(
                    swings_df["t_sec"].to_numpy(), gps_t_offset, gps_lat, gps_lon, window_s=0.5,
                )
                sx, sy = transform_points(
                    swing_positions["lat"].to_numpy(),
                    swing_positions["long"].to_numpy(),
                    court, flip=flip,
                )
                valid_pos = np.isfinite(sx) & np.isfinite(sy)
                sx, sy = sx[valid_pos], sy[valid_pos]
                swings_valid = swings_df[valid_pos].reset_index(drop=True)

                st.markdown(f"**{valid_pos.sum()} of {len(swings_df)} swings** "
                            "could be positioned on the court.")

                if len(sx):
                    fig = make_court_figure(title="Swings by type")
                    type_colours = {"forehand": "#dd6b20", "backhand": "#319795", "serve": "#d53f8c", "overhead": "#6b46c1"}
                    for swing_type, colour in type_colours.items():
                        m = (swings_valid["type"] == swing_type).to_numpy()
                        if m.any():
                            fig.add_trace(go.Scatter(
                                x=sx[m], y=sy[m],
                                mode="markers", name=swing_type.capitalize(),
                                marker=dict(size=7, color=colour, opacity=0.6,
                                            line=dict(width=0.5, color="white")),
                                hovertext=[f"t={t:.0f}s · yaw {y:.0f}°/s"
                                           for t, y in zip(
                                               swings_valid["t_sec"][m],
                                               swings_valid["yaw_dps"][m])],
                                hoverinfo="text",
                            ))
                    fig.update_layout(legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.01,
                                                   bgcolor="rgba(255,255,255,0.8)"))
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No swings could be positioned.")
            else:
                st.info("No swings detected yet.")

        # ---------------- Heatmap ----------------
        with court_tab3:
            # All GPS points transformed for heatmap
            all_x, all_y = transform_points(gps_lat, gps_lon, court, flip=flip)
            bin_size = st.slider("Heatmap bin size (m)", 0.5, 3.0, 1.0, 0.25, key="heatmap_bin")
            fig = make_court_figure(title="Time spent on court")
            add_heatmap(fig, all_x, all_y, bin_size=bin_size, opacity=0.6)
            st.plotly_chart(fig, use_container_width=True)


# -----------------------------------------------------------------------------
# Balance / stability metrics
# -----------------------------------------------------------------------------
st.subheader("⚖️ Balance & stability (exploratory)")
st.caption(
    "Proxies for biomechanical balance derived from torso IMU. Best for "
    "**within-athlete** trends and L/R asymmetry — not validated for absolute "
    "cross-athlete comparison. Lower wobble & settle times = more stable."
)

# Compute metric tables. Only run if we actually have events.
ls_df = landing_stability(jumps_df, accel_mag, rot_roll, rot_pitch) if len(jumps_df) else pd.DataFrame()
cs_df = cod_stability(cods_df, accel_mag, rot_roll, rot_pitch) if len(cods_df) else pd.DataFrame()
sb_df = shot_balance(swings_df, accel_mag, accel_side, accel_fwd, rot_roll, rot_pitch) if len(swings_df) else pd.DataFrame()

bal_tab1, bal_tab2, bal_tab3, bal_tab4 = st.tabs([
    "Landings", "Changes of direction", "Shots", "Asymmetry & trends"
])

with bal_tab1:
    if len(ls_df):
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg settle time", f"{ls_df['settle_s'].mean():.2f} s",
                  help="Seconds for torso accel to return to ~1g after landing.")
        c2.metric("Avg post-landing wobble", f"{ls_df['wobble_rms'].mean():.2f} g",
                  help="RMS deviation from 1g in the second after landing. Higher = more oscillation.")
        c3.metric("Avg orientation swing", f"{ls_df['orient_dev'].mean():.0f}°/s",
                  help="Peak-to-peak roll/pitch rotation rate range during landing.")

        st.markdown("**Per-landing detail**")
        display = ls_df.copy().round(2)
        display.columns = ["Time (s)", "Height (cm)", "Settle (s)", "Wobble (g)", "Orient swing"]
        st.dataframe(display, use_container_width=True, height=300)
    else:
        st.info("No jumps detected, so no landing metrics. Try lowering the minimum flight duration.")

with bal_tab2:
    if len(cs_df):
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg settle time", f"{cs_df['settle_s'].mean():.2f} s")
        c2.metric("Avg post-COD wobble", f"{cs_df['wobble_rms'].mean():.2f} g")
        c3.metric("Avg orientation swing", f"{cs_df['orient_dev'].mean():.0f}°/s")

        st.markdown("**Per-COD detail**")
        display = cs_df.copy().round(2)
        display.columns = ["Time (s)", "Direction", "Lateral (g)", "Settle (s)", "Wobble (g)", "Orient swing"]
        st.dataframe(display, use_container_width=True, height=300)
    else:
        st.info("No CODs detected, so no post-COD metrics.")

with bal_tab3:
    if len(sb_df):
        st.caption(
            "Measured in a ±150 ms window around the swing peak — so these reflect "
            "balance **at contact**, not how she moved afterwards (since she's "
            "almost always running for the next ball)."
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg planted score", f"{sb_df['planted_score'].mean():.2f}",
                  help="0–1. Higher = more planted/stable at contact. Combines lateral and forward motion.")
        c2.metric("Avg lateral motion at impact", f"{sb_df['lateral_motion_g'].mean():.2f} g",
                  help="Mean sideways acceleration at impact. High = hitting on the run.")
        c3.metric("Avg tilt rate", f"{sb_df['tilt_rate'].mean():.0f}°/s",
                  help="Roll+pitch rotation rate at impact. High = torso falling sideways/leaning out.")

        st.markdown("**Per-swing balance at impact**")
        display = sb_df.copy().round(2)
        display.columns = ["Time (s)", "Type", "Lateral (g)", "Forward (g)", "Tilt (°/s)", "Planted"]
        st.dataframe(display, use_container_width=True, height=300)

        # Quick visual: planted score by shot type
        st.markdown("**Planted score distribution by shot type**")
        box = go.Figure()
        for swing_type, colour in [("forehand", "#dd6b20"), ("backhand", "#319795"), ("serve", "#d53f8c"), ("overhead", "#6b46c1")]:
            sub = sb_df[sb_df["type"] == swing_type]
            if len(sub):
                box.add_trace(go.Box(
                    y=sub["planted_score"], name=swing_type.capitalize(),
                    marker_color=colour, boxmean=True,
                ))
        box.update_layout(yaxis_title="Planted score (0–1, higher = more stable)",
                          height=320, showlegend=False)
        st.plotly_chart(box, use_container_width=True)
    else:
        st.info("No swings detected, so no shot-balance metrics.")

with bal_tab4:
    st.markdown("### Left/right COD asymmetry")
    st.caption("Big differences between L and R can flag a side that needs work, or a compensating injury. "
               "Within ~10% is usually unremarkable.")
    if len(cs_df) >= 4:
        cod_asym = cod_asymmetry(cs_df)
        if cod_asym:
            st.markdown("**Mean values by side**")
            by_side = cod_asym["by_side"].round(3)
            by_side.columns = ["Wobble (g)", "Settle (s)", "Orient swing (°/s)"]
            st.dataframe(by_side, use_container_width=True)

            if "asymmetry_pct" in cod_asym:
                pct = cod_asym["asymmetry_pct"]
                a1, a2, a3 = st.columns(3)
                a1.metric("Wobble asymmetry", f"{pct['wobble_rms']:.1f} %")
                a2.metric("Settle asymmetry", f"{pct['settle_s']:.1f} %")
                a3.metric("Orient asymmetry", f"{pct['orient_dev']:.1f} %")
    else:
        st.info("Need at least 4 CODs to compute asymmetry.")

    st.divider()

    st.markdown("### Forehand vs backhand balance")
    if len(sb_df) >= 4:
        sw_asym = swing_asymmetry(sb_df)
        if sw_asym:
            st.markdown("**Mean values by shot type** (at impact)")
            by_type = sw_asym["by_type"].round(3)
            by_type.columns = ["Lateral motion (g)", "Tilt rate (°/s)", "Planted score"]
            st.dataframe(by_type, use_container_width=True)

            if "fh_bh_asymmetry_pct" in sw_asym:
                pct = sw_asym["fh_bh_asymmetry_pct"]
                a1, a2, a3 = st.columns(3)
                a1.metric("FH/BH lateral asymmetry", f"{pct['lateral_motion_g']:.1f} %")
                a2.metric("FH/BH tilt asymmetry", f"{pct['tilt_rate']:.1f} %")
                a3.metric("FH/BH planted asymmetry", f"{pct['planted_score']:.1f} %")
    else:
        st.info("Need at least 4 swings to compute FH/BH asymmetry.")

    st.divider()

    st.markdown("### Stability over the session")
    st.caption("Rising wobble or settle time across the session can indicate fatigue. "
               "Watch for an uptick in the last third.")

    n_bins = st.slider("Number of time bins", 3, 12, 6, key="trend_bins")

    if len(cs_df) >= n_bins:
        trend_df = session_trend(cs_df, "t_sec", "wobble_rms", n_bins=n_bins)
        if len(trend_df):
            trend_fig = go.Figure()
            trend_fig.add_trace(go.Bar(
                x=trend_df["t_midpoint_s"] / 60, y=trend_df["mean"],
                text=[f"n={n}" for n in trend_df["count"]], textposition="outside",
                marker_color="#e53e3e", name="COD wobble",
            ))
            trend_fig.update_layout(
                title="Post-COD wobble over the session",
                xaxis_title="Session time (min)", yaxis_title="Mean wobble (g)",
                height=300, showlegend=False,
            )
            st.plotly_chart(trend_fig, use_container_width=True)
    else:
        st.info(f"Need at least {n_bins} CODs to bin across the session.")

    if len(sb_df) >= n_bins:
        trend_sw = session_trend(sb_df, "t_sec", "planted_score", n_bins=n_bins)
        if len(trend_sw):
            trend_fig2 = go.Figure()
            trend_fig2.add_trace(go.Bar(
                x=trend_sw["t_midpoint_s"] / 60, y=trend_sw["mean"],
                text=[f"n={n}" for n in trend_sw["count"]], textposition="outside",
                marker_color="#dd6b20", name="Planted score",
            ))
            trend_fig2.update_layout(
                title="Planted-at-impact score over the session (higher = more stable)",
                xaxis_title="Session time (min)", yaxis_title="Mean planted score",
                height=300, showlegend=False,
            )
            st.plotly_chart(trend_fig2, use_container_width=True)


# -----------------------------------------------------------------------------
# SportsCode XML export
# -----------------------------------------------------------------------------
st.subheader("🎬 Export to SportsCode XML")
st.caption(
    "Build a Hudl SportsCode-compatible XML file from all detected events "
    "(jumps, changes of direction, and swings). Use the offset slider to align "
    "with your video timeline."
)

# Use the swing table with GPS speeds if it was built in this run; else use plain swings.
try:
    swings_for_export = swings_with_speed  # type: ignore[name-defined]
except NameError:
    swings_for_export = swings_df

events_df = build_events_dataframe(jumps_df, cods_df, swings_for_export)

if len(events_df) == 0:
    st.info("No events detected yet — adjust the detection thresholds in the sidebar first.")
else:
    # Counts by code, so the user knows what's going in
    code_counts = events_df["code"].value_counts().to_dict()
    st.markdown("**Events to export:** " + ", ".join(f"{v} × {k}" for k, v in code_counts.items()))

    col_a, col_b, col_c = st.columns(3)
    pre_s = col_a.number_input(
        "Clip starts N seconds before event", min_value=0.0, max_value=10.0, value=1.0, step=0.5,
        key="xml_pre_s",
    )
    post_s = col_b.number_input(
        "Clip ends N seconds after event", min_value=0.0, max_value=15.0, value=2.0, step=0.5,
        key="xml_post_s",
    )
    video_offset = col_c.number_input(
        "Video start offset (s)",
        min_value=-3600.0, max_value=3600.0, value=0.0, step=0.5,
        help="Seconds to add to every event time. Positive shifts events later in the video, "
             "negative shifts them earlier. Use this to align with video that didn't start "
             "at the same moment as the IMU recording.",
        key="xml_video_offset",
    )

    xml_bytes = build_sportscode_xml(
        events_df,
        pre_seconds=float(pre_s),
        post_seconds=float(post_s),
        video_offset_seconds=float(video_offset),
    )

    # Build a sensible filename from the metadata
    device_id = meta.get("DeviceId", "device").replace(" ", "_")
    ref_dt = session_start_utc.strftime("%Y%m%d_%H%M") if session_start_utc else "session"
    fname = f"tennis_events_{device_id}_{ref_dt}.xml"

    st.download_button(
        "⬇️ Download SportsCode XML",
        data=xml_bytes,
        file_name=fname,
        mime="application/xml",
        type="primary",
    )

    with st.expander("Preview first instance (decoded UTF-16)"):
        # Show ~30 lines so you can sanity check the structure
        preview = xml_bytes.decode("utf-16")
        first_30 = "\n".join(preview.splitlines()[:30])
        st.code(first_30, language="xml")


# -----------------------------------------------------------------------------
# Footer notes
# -----------------------------------------------------------------------------
with st.expander("ℹ️ How detection works & known limitations"):
    st.markdown("""
**Jumps** — detected as a window of low total acceleration (the body is in free-fall, so the IMU registers ~0g) bounded by a landing impact. Height is estimated from airtime using `h = g·t²/8`. Assumes a roughly symmetric jump and that the device is worn on the torso. A skipping/shuffling motion can produce false positives at very low thresholds.

**Changes of direction** — high lateral acceleration coinciding with high yaw rotation rate. The refractory window prevents one cut being counted multiple times. Light jogging turns will not trigger; sharp planted cuts will.

**Swings** — large peaks in torso yaw rate. Sign of yaw separates forehand from backhand (flipped for left-handers). Serves are filtered out by their distinctive upward pitch signature.

**Balance metrics** — exploratory proxies, not validated clinical scores. They measure torso settling time, oscillation, and orientation change around each event. Best used for within-athlete trends and L/R asymmetry. Treat any single session number with caution; track them across sessions to look for changes.

**Honest limitations:**
- Without ground truth (e.g. video of the session), every threshold is best-effort. Tune them until counts look right and use the same settings across sessions for fair comparisons.
- Forehands and serves can look similar when a player serves with low pitch movement. If serve counts look low, drop the pitch threshold.
- Practice rallies, mishits, and warm-up shots all count as swings — the model doesn't know intent.
- Jumps from a low base (split-step shuffles) may be missed; very stiff landings may be missed if the impact accelerometer signal is short.
""")
