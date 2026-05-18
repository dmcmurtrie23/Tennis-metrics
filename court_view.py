"""
Tennis court visualisation with auto-detected orientation from GPS.

Approach:
  1. Convert lat/long to local meters (equirectangular projection — good enough
     for a few hundred metres of variation).
  2. Find the principal axis of GPS variance (PCA) — that's the long axis of
     the court (player moves baseline-to-baseline more than side-to-side over
     a session, almost always).
  3. Rotate the points into court-aligned coordinates.
  4. Centre everything so (0, 0) is the centre of the court.
  5. Plot the court lines at standard dimensions and overlay events.

Honest caveats:
  - GPS accuracy is 2-5m at this scale. Treat positions as *approximate* and
    look for cluster patterns, not exact spots.
  - The principal axis detection assumes the player moved more along the
    baseline-to-baseline direction than across — usually true, but if she
    spent the session shadow-volleying at the net it might flip.
  - Court orientation may be off by 180° (we can't tell from points alone
    which baseline is which). The "Flip court" toggle in the UI handles this.

Court dimensions (singles):
  Length: 23.77 m  (baseline to baseline)
  Width:  8.23 m   (singles); 10.97 m (doubles)
  Service line: 6.40 m from net
  Centre service line goes through the middle of each service box
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Standard tennis court dimensions in metres
COURT_LENGTH = 23.77
COURT_WIDTH_SINGLES = 8.23
COURT_WIDTH_DOUBLES = 10.97
SERVICE_LINE_FROM_NET = 6.40
NET_HEIGHT = 0.914  # not used in 2D view but kept for completeness


def latlon_to_meters(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Equirectangular projection: lat/lon → metres, centred on the mean position.
    Good to <1% over a tennis-court-sized area.
    """
    lat_mean = float(np.nanmean(lat))
    lon_mean = float(np.nanmean(lon))
    # 1 degree latitude ≈ 111,320 m. Longitude scales by cos(latitude).
    metres_per_deg_lat = 111_320.0
    metres_per_deg_lon = 111_320.0 * np.cos(np.deg2rad(lat_mean))
    y = (lat - lat_mean) * metres_per_deg_lat   # north positive
    x = (lon - lon_mean) * metres_per_deg_lon   # east positive
    return x, y


def auto_detect_court(lat: np.ndarray, lon: np.ndarray) -> dict:
    """
    Detect the court's principal axis from a session's GPS points.

    Returns dict with:
        centre_lat, centre_lon : court centre (median of points)
        rotation_rad           : angle to rotate points into court-aligned space
                                 (so the long axis aligns with the y-axis of the plot)
        extent_long, extent_short : observed extents in the long/short directions
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    mask = np.isfinite(lat) & np.isfinite(lon)
    lat, lon = lat[mask], lon[mask]
    if len(lat) < 50:
        raise ValueError("Not enough GPS points for court detection (need ≥ 50).")

    x, y = latlon_to_meters(lat, lon)

    # PCA on (x, y) — first eigenvector is the principal axis (long axis of court)
    points = np.column_stack([x, y])
    # Use median-centred PCA for robustness to outliers (player walking off court)
    centred = points - np.median(points, axis=0)
    cov = np.cov(centred.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigh returns ascending — flip so first is largest
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    principal = eigvecs[:, 0]  # long axis direction
    # angle of principal axis measured from +y axis (CCW positive)
    angle_from_y = np.arctan2(principal[0], principal[1])

    # Rotate points so principal axis points along +y.
    # If principal sits at angle θ from +y (CCW), we need to rotate the world
    # by +θ (CCW) so that the principal axis maps to +y.
    rotation = angle_from_y
    cos_r, sin_r = np.cos(rotation), np.sin(rotation)
    R = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
    rotated = centred @ R.T

    return {
        "centre_lat": float(np.median(lat)),
        "centre_lon": float(np.median(lon)),
        "rotation_rad": float(rotation),
        "extent_long": float(np.percentile(rotated[:, 1], 95) - np.percentile(rotated[:, 1], 5)),
        "extent_short": float(np.percentile(rotated[:, 0], 95) - np.percentile(rotated[:, 0], 5)),
        "rotated_x": rotated[:, 0],   # for diagnostics / heatmap
        "rotated_y": rotated[:, 1],
    }


def transform_points(
    lat: np.ndarray, lon: np.ndarray, court: dict, flip: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform arbitrary lat/lon points into court-aligned metres using detected court."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)

    # Use the same projection origin as detection (the median, applied via centring below)
    lat_mean = court["centre_lat"]
    lon_mean = court["centre_lon"]
    metres_per_deg_lat = 111_320.0
    metres_per_deg_lon = 111_320.0 * np.cos(np.deg2rad(lat_mean))
    y = (lat - lat_mean) * metres_per_deg_lat
    x = (lon - lon_mean) * metres_per_deg_lon

    rotation = court["rotation_rad"]
    cos_r, sin_r = np.cos(rotation), np.sin(rotation)
    R = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
    rotated = np.column_stack([x, y]) @ R.T
    rx, ry = rotated[:, 0], rotated[:, 1]
    if flip:
        rx = -rx
        ry = -ry
    return rx, ry


def add_court_lines(fig: go.Figure, doubles: bool = True) -> None:
    """Draw the tennis court lines on a Plotly figure."""
    half_width = (COURT_WIDTH_DOUBLES if doubles else COURT_WIDTH_SINGLES) / 2
    singles_half = COURT_WIDTH_SINGLES / 2
    half_length = COURT_LENGTH / 2
    sv = SERVICE_LINE_FROM_NET

    line_kwargs = dict(line=dict(color="white", width=2), fillcolor=None, layer="below")

    # Court rectangle (doubles)
    fig.add_shape(type="rect", x0=-half_width, y0=-half_length,
                  x1=half_width, y1=half_length, **line_kwargs)
    # Singles sidelines
    fig.add_shape(type="line", x0=-singles_half, y0=-half_length,
                  x1=-singles_half, y1=half_length, **line_kwargs)
    fig.add_shape(type="line", x0=singles_half, y0=-half_length,
                  x1=singles_half, y1=half_length, **line_kwargs)
    # Net (horizontal at y=0)
    fig.add_shape(type="line", x0=-half_width, y0=0, x1=half_width, y1=0,
                  line=dict(color="white", width=3), layer="below")
    # Service lines
    fig.add_shape(type="line", x0=-singles_half, y0=sv, x1=singles_half, y1=sv, **line_kwargs)
    fig.add_shape(type="line", x0=-singles_half, y0=-sv, x1=singles_half, y1=-sv, **line_kwargs)
    # Centre service line
    fig.add_shape(type="line", x0=0, y0=-sv, x1=0, y1=sv, **line_kwargs)
    # Centre mark on baselines (small tick)
    fig.add_shape(type="line", x0=0, y0=half_length - 0.3, x1=0, y1=half_length, **line_kwargs)
    fig.add_shape(type="line", x0=0, y0=-half_length, x1=0, y1=-half_length + 0.3, **line_kwargs)


def make_court_figure(title: str = "Tennis court") -> go.Figure:
    """Create a Plotly figure with the court drawn, aspect-locked, ready for overlay."""
    fig = go.Figure()
    add_court_lines(fig, doubles=True)
    # Set scene
    pad = 3  # metres of buffer around the court
    fig.update_layout(
        title=title,
        plot_bgcolor="#4a6c52",   # tennis-green
        paper_bgcolor="white",
        xaxis=dict(
            range=[-COURT_WIDTH_DOUBLES/2 - pad, COURT_WIDTH_DOUBLES/2 + pad],
            showgrid=False, zeroline=False, showticklabels=False,
            scaleanchor="y", scaleratio=1,
        ),
        yaxis=dict(
            range=[-COURT_LENGTH/2 - pad, COURT_LENGTH/2 + pad],
            showgrid=False, zeroline=False, showticklabels=False,
        ),
        height=720,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Event position lookup
# ---------------------------------------------------------------------------

def positions_for_events(
    event_times_s: np.ndarray,
    gps_t_offset_s: np.ndarray,
    gps_lat: np.ndarray,
    gps_lon: np.ndarray,
    window_s: float = 0.5,
) -> pd.DataFrame:
    """
    For each event time (seconds from IMU start), look up the GPS position
    by averaging the nearest GPS samples within ±window_s. Returns NaN if
    no GPS samples are nearby.
    """
    lats, lons, ns = [], [], []
    for t in event_times_s:
        mask = (gps_t_offset_s >= t - window_s) & (gps_t_offset_s <= t + window_s)
        if mask.any():
            lats.append(float(np.nanmean(gps_lat[mask])))
            lons.append(float(np.nanmean(gps_lon[mask])))
            ns.append(int(mask.sum()))
        else:
            lats.append(np.nan)
            lons.append(np.nan)
            ns.append(0)
    return pd.DataFrame({"lat": lats, "long": lons, "n_samples": ns})


# ---------------------------------------------------------------------------
# Heatmap overlay
# ---------------------------------------------------------------------------

def add_heatmap(fig: go.Figure, x: np.ndarray, y: np.ndarray, bin_size: float = 1.0,
                opacity: float = 0.55) -> None:
    """Overlay a 2D histogram of positions on the court."""
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if len(x) == 0:
        return
    half_w = COURT_WIDTH_DOUBLES / 2 + 3
    half_l = COURT_LENGTH / 2 + 3
    x_bins = np.arange(-half_w, half_w + bin_size, bin_size)
    y_bins = np.arange(-half_l, half_l + bin_size, bin_size)
    H, xe, ye = np.histogram2d(x, y, bins=[x_bins, y_bins])
    fig.add_trace(go.Heatmap(
        x=(xe[:-1] + xe[1:]) / 2,
        y=(ye[:-1] + ye[1:]) / 2,
        z=H.T,
        colorscale=[[0, "rgba(0,0,0,0)"], [0.01, "rgba(255,255,0,0.2)"],
                    [0.5, "rgba(255,140,0,0.8)"], [1, "rgba(255,0,0,1)"]],
        opacity=opacity,
        showscale=False,
        hovertemplate="x: %{x:.1f} m<br>y: %{y:.1f} m<br>count: %{z}<extra></extra>",
    ))
