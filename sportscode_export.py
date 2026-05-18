"""
SportsCode XML exporter.

Builds a Hudl SportsCode-compatible XML file from the events detected by the
tennis analyser. The file is UTF-16 LE with BOM (this matches what SportsCode
itself produces and what most parsers in the AFL/tennis analysis ecosystem
expect).

Structure:
    <file>
      <ALL_INSTANCES>
        <instance>
          <ID>...</ID>
          <start>...</start>     # seconds, float
          <end>...</end>         # seconds, float
          <code>...</code>       # category, e.g. "Forehand"
          <label>
            <group>...</group>
            <text>...</text>
          </label>
          ... more <label> children ...
        </instance>
        ...
      </ALL_INSTANCES>
      <ROWS>
        <row>
          <code>Forehand</code>
          <R>1.0</R>              # 0..1 colour components
          <G>0.45</G>
          <B>0.12</B>
        </row>
        ...
      </ROWS>
    </file>

Colour values in SportsCode XML are 0..1 floats (not 0..255 ints) — the
ROWS block at the end defines the timeline colour per category.
"""

from __future__ import annotations

from typing import Iterable
from xml.sax.saxutils import escape

import pandas as pd

# Colour map for each event code. RGB floats in 0..1.
EVENT_COLOURS = {
    "Forehand": (0.87, 0.42, 0.13),   # orange
    "Backhand": (0.19, 0.59, 0.58),   # teal
    "Serve":    (0.84, 0.25, 0.55),   # magenta
    "Overhead": (0.42, 0.27, 0.76),   # purple
    "Jump":     (0.22, 0.63, 0.41),   # green
    "COD":      (0.90, 0.30, 0.24),   # red
}


def _fmt_float(x: float) -> str:
    """Match the precision used in the reference SportsCode file (~14 dp)."""
    return f"{x:.14f}".rstrip("0").rstrip(".") if "." in f"{x:.14f}" else f"{x}"


def _label(group: str, text: str) -> str:
    return (
        "<label>\n"
        f"<group>{escape(group)}</group>\n"
        f"<text>{escape(str(text))}</text>\n"
        "</label>\n"
    )


def _instance(
    inst_id: int,
    start: float,
    end: float,
    code: str,
    labels: list[tuple[str, str]],
) -> str:
    parts = [
        "<instance>\n",
        f"<ID>{inst_id}</ID>\n",
        f"<start>{_fmt_float(max(0.0, start))}</start>\n",
        f"<end>{_fmt_float(max(0.0, end))}</end>\n",
        f"<code>{escape(code)}</code>\n",
    ]
    for group, text in labels:
        parts.append(_label(group, text))
    parts.append("</instance>\n")
    return "".join(parts)


def _row(code: str, rgb: tuple[float, float, float]) -> str:
    r, g, b = rgb
    return (
        "<row>\n"
        f"<code>{escape(code)}</code>\n"
        f"<R>{r}</R>\n"
        f"<G>{g}</G>\n"
        f"<B>{b}</B>\n"
        "</row>\n"
    )


def build_events_dataframe(
    jumps_df: pd.DataFrame,
    cods_df: pd.DataFrame,
    swings_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine all detected events into a single timeline-sorted dataframe.

    Each row gets:
      - t_sec: event time in seconds from IMU start
      - code:  category for SportsCode (e.g. "Forehand")
      - labels: list of (group, text) tuples for the <label> children
    """
    rows: list[dict] = []

    # Jumps
    if jumps_df is not None and len(jumps_df):
        for _, j in jumps_df.iterrows():
            rows.append({
                "t_sec": float(j["t_start"]),
                "code": "Jump",
                "labels": [
                    ("HEIGHT_CM", f"{j['height_cm']:.0f}"),
                    ("AIRTIME_MS", f"{j['flight_ms']:.0f}"),
                ],
            })

    # Changes of direction
    if cods_df is not None and len(cods_df):
        for _, c in cods_df.iterrows():
            rows.append({
                "t_sec": float(c["t_sec"]),
                "code": "COD",
                "labels": [
                    ("DIRECTION", str(c["direction"]).upper()),
                    ("LATERAL_G", f"{c['lateral_g']:.2f}"),
                    ("YAW_DPS", f"{c['yaw_dps']:.0f}"),
                ],
            })

    # Swings — code is the swing type capitalised (Forehand/Backhand/Serve)
    if swings_df is not None and len(swings_df):
        for _, s in swings_df.iterrows():
            code = str(s["type"]).capitalize()
            labels = [
                ("YAW_DPS", f"{s['yaw_dps']:.0f}"),
                ("PEAK_G", f"{s['peak_mag_g']:.2f}"),
            ]
            # If GPS speed columns are present, include them
            if "approach_kph" in s and pd.notna(s.get("approach_kph")):
                labels.append(("APPROACH_KPH", f"{s['approach_kph']:.1f}"))
            if "recovery_kph" in s and pd.notna(s.get("recovery_kph")):
                labels.append(("RECOVERY_KPH", f"{s['recovery_kph']:.1f}"))
            rows.append({
                "t_sec": float(s["t_sec"]),
                "code": code,
                "labels": labels,
            })

    events = pd.DataFrame(rows)
    if len(events):
        events = events.sort_values("t_sec").reset_index(drop=True)
    return events


def build_sportscode_xml(
    events: pd.DataFrame,
    pre_seconds: float = 1.0,
    post_seconds: float = 2.0,
    video_offset_seconds: float = 0.0,
) -> bytes:
    """
    Build the SportsCode XML and return UTF-16 LE encoded bytes (with BOM).

    Parameters
    ----------
    events : DataFrame with columns 't_sec', 'code', and 'labels' (list of (group, text)).
    pre_seconds, post_seconds : clip window around each event.
    video_offset_seconds : add to every timestamp so clips align with the video timeline.
        Positive = events come later in the video than in the IMU file.
        Negative = events come earlier in the video.
    """
    lines = ["<file>\n", "<ALL_INSTANCES>\n"]

    seen_codes: list[str] = []
    for i, row in enumerate(events.itertuples(index=False), start=1):
        t = float(row.t_sec) + video_offset_seconds
        start = t - pre_seconds
        end = t + post_seconds
        code = str(row.code)
        labels = list(row.labels) if row.labels else []
        # Always include an EVENT_TIME label for traceability
        labels = [("EVENT_TIME_S", f"{t:.2f}")] + labels
        lines.append(_instance(i, start, end, code, labels))
        if code not in seen_codes:
            seen_codes.append(code)

    lines.append("</ALL_INSTANCES>\n")

    # ROWS block — one entry per code we actually emitted, with consistent colour
    lines.append("<ROWS>\n")
    for code in seen_codes:
        rgb = EVENT_COLOURS.get(code, (0.5, 0.5, 0.5))
        lines.append(_row(code, rgb))
    lines.append("</ROWS>\n")
    lines.append("</file>\n")

    body = "".join(lines)
    # UTF-16 LE with BOM — matches the reference file's encoding exactly.
    return body.encode("utf-16")
