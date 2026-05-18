"""
OpenField Cloud Connect API helper.

Region base URLs (Connect API v6):
  AU (APAC): https://connect-au.catapultsports.com/api/v6
  EU       : https://connect-eu.catapultsports.com/api/v6
  US       : https://connect-us.catapultsports.com/api/v6

Auth: Bearer token (a long-lived API token generated from
OpenField Cloud → Settings → API Tokens). Treat the token like a password —
this module never logs or persists it.

The 10 Hz sensor endpoint returns per-sample GPS data with these fields:
  lat, long, x, y      — position
  v                    — velocity (m/s, smoothed)
  rv                   — raw velocity (m/s)
  o                    — odometer (m)
  a                    — acceleration (m/s^2)
  hr, pl, sl, mp, alt  — physiological/derived
  pq, ref, hdop        — fix quality
plus a timestamp field. Field-name conventions vary slightly between firmware
versions; we normalise the timestamp column on read.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import requests

REGION_BASE_URLS = {
    "AU": "https://connect-au.catapultsports.com/api/v6",
    "EU": "https://connect-eu.catapultsports.com/api/v6",
    "US": "https://connect-us.catapultsports.com/api/v6",
}


class OpenFieldError(Exception):
    """Raised for any non-recoverable API problem."""


@dataclass
class OpenFieldClient:
    token: str
    region: str = "AU"
    timeout: int = 60

    @property
    def base_url(self) -> str:
        if self.region not in REGION_BASE_URLS:
            raise OpenFieldError(f"Unknown region '{self.region}'. Expected one of: {list(REGION_BASE_URLS)}")
        return REGION_BASE_URLS[self.region]

    @property
    def headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json",
        }

    # --- low-level GET with friendly errors ----------------------------------
    def _get(self, path: str, params: Optional[dict] = None) -> list | dict:
        url = f"{self.base_url}{path}"
        try:
            r = requests.get(url, headers=self.headers, params=params, timeout=self.timeout)
        except requests.exceptions.RequestException as e:
            raise OpenFieldError(f"Network error contacting OpenField Cloud: {e}") from e

        if r.status_code == 401:
            raise OpenFieldError("401 Unauthorized — the token is invalid, expired, or for a different region.")
        if r.status_code == 403:
            raise OpenFieldError("403 Forbidden — the token doesn't have permission for this endpoint. "
                                 "10 Hz sensor data needs the 'GPS' module enabled on the account.")
        if r.status_code == 404:
            raise OpenFieldError(f"404 Not Found at {path}. The activity or athlete ID may be wrong, "
                                 "or this account doesn't expose this endpoint.")
        if r.status_code == 429:
            raise OpenFieldError("429 Too Many Requests — Catapult rate-limits the API. "
                                 "Wait ~60s and try again.")
        if not r.ok:
            raise OpenFieldError(f"HTTP {r.status_code} from {path}: {r.text[:300]}")

        try:
            return r.json()
        except ValueError as e:
            raise OpenFieldError(f"Response from {path} was not valid JSON.") from e

    # --- public methods ------------------------------------------------------
    def list_activities(self, start_time: Optional[int] = None, end_time: Optional[int] = None) -> pd.DataFrame:
        """Return all activities visible to this token. Optional UNIX-timestamp filters."""
        params = {}
        if start_time is not None:
            params["start_time"] = int(start_time)
        if end_time is not None:
            params["end_time"] = int(end_time)
        data = self._get("/activities", params or None)
        if not isinstance(data, list):
            raise OpenFieldError("Unexpected response from /activities (expected a list).")
        # Flatten the most useful columns
        rows = []
        for a in data:
            rows.append({
                "id": a.get("id"),
                "name": a.get("name", ""),
                "start_time": a.get("start_time"),
                "end_time": a.get("end_time"),
                "athlete_count": a.get("athlete_count"),
                "period_count": a.get("period_count"),
                "venue_name": (a.get("venue") or {}).get("name", ""),
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df["start_dt"] = pd.to_datetime(df["start_time"], unit="s", errors="coerce", utc=True)
            df = df.sort_values("start_dt", ascending=False).reset_index(drop=True)
        return df

    def list_athletes_in_activity(self, activity_id: str) -> pd.DataFrame:
        data = self._get(f"/activities/{activity_id}/athletes")
        if not isinstance(data, list):
            raise OpenFieldError("Unexpected response from athletes endpoint.")
        rows = []
        for a in data:
            rows.append({
                "id": a.get("id"),
                "first_name": a.get("first_name", ""),
                "last_name": a.get("last_name", ""),
                "jersey": a.get("jersey", ""),
                "device_id": a.get("device_id"),
            })
        return pd.DataFrame(rows)

    def get_sensor_data(self, activity_id: str, athlete_id: str) -> pd.DataFrame:
        """
        Fetch 10 Hz GPS sensor data for a single athlete in an activity.

        Returns a DataFrame with columns including v (velocity m/s) and ts (UTC datetime).
        Raises OpenFieldError if the endpoint isn't available or returns nothing useful.

        Response shape (Connect v6): a list of envelope objects, one per stream
        (typically just one: stream_type='gps'). Each envelope has metadata
        (athlete_id, device_id, stream_type, ...) plus a nested 'data' list
        holding the actual 10 Hz samples.
        """
        response = self._get(f"/activities/{activity_id}/athletes/{athlete_id}/sensor")

        # Normalise to a list of envelopes
        if isinstance(response, dict):
            envelopes = [response]
        elif isinstance(response, list):
            envelopes = response
        else:
            raise OpenFieldError("Sensor endpoint returned an unexpected shape.")

        if not envelopes:
            raise OpenFieldError(
                "Sensor endpoint returned no streams. Likely the GPS module isn't enabled "
                "for this account/activity, or the activity has no GPS data."
            )

        # Prefer the GPS stream when there are multiple (e.g. gps + imu).
        gps_envelopes = [e for e in envelopes if e.get("stream_type") == "gps"]
        envelope = (gps_envelopes or envelopes)[0]

        samples = envelope.get("data") or []
        if not samples:
            raise OpenFieldError(
                "GPS stream is present but contains 0 samples. This usually means: "
                "(a) the session was indoor and GPS captured nothing, or "
                "(b) GPS recording was disabled on this device for this activity."
            )

        df = pd.DataFrame(samples)
        available_cols = list(df.columns)

        # Normalise timestamp column — Catapult uses different keys across firmware/API versions.
        # 'cs' is centisecond time (1/100s since epoch — needs scaling).
        # 'ts'/'timestamp'/'time' are usually UNIX seconds.
        ts_candidates_sec = ("ts", "timestamp", "time", "t")
        ts_candidates_cs = ("cs", "centiseconds", "centisec_time")

        ts_col_sec = next((c for c in ts_candidates_sec if c in df.columns), None)
        ts_col_cs = next((c for c in ts_candidates_cs if c in df.columns), None)

        if ts_col_sec is not None:
            df["ts"] = pd.to_datetime(df[ts_col_sec], unit="s", errors="coerce", utc=True)
        elif ts_col_cs is not None:
            # centiseconds → seconds
            df["ts"] = pd.to_datetime(df[ts_col_cs] / 100.0, unit="s", errors="coerce", utc=True)
        else:
            raise OpenFieldError(
                f"No timestamp column in sensor response. Available columns: {available_cols}. "
                "Please share this list so the client can be updated."
            )

        # Velocity column — try the known names in order of preference.
        # 'v' (smoothed) and 'rv' (raw) from older docs; 'velocity', 'speed', 'vel' are plausible v6 names.
        velocity_candidates = ("v", "velocity", "vel", "speed", "rv", "raw_velocity")
        vel_col = next((c for c in velocity_candidates if c in df.columns), None)
        if vel_col is None:
            raise OpenFieldError(
                f"No velocity column in sensor response. Available columns: {available_cols}. "
                "Please share this list so the client can be updated."
            )
        if vel_col != "v":
            df["v"] = df[vel_col]

        # Latitude/longitude — keep them under standard names if present.
        # Different Catapult firmware uses 'lat'/'long', 'latitude'/'longitude', 'la'/'lo'.
        lat_candidates = ("lat", "latitude", "la")
        lon_candidates = ("long", "lon", "longitude", "lo", "lng")
        lat_col = next((c for c in lat_candidates if c in df.columns), None)
        lon_col = next((c for c in lon_candidates if c in df.columns), None)
        if lat_col and lat_col != "lat":
            df["lat"] = df[lat_col]
        if lon_col and lon_col != "long":
            df["long"] = df[lon_col]

        df = df.dropna(subset=["ts", "v"]).reset_index(drop=True)
        return df
