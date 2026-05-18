# Tennis IMU Session Analyser

Streamlit app for analysing Catapult OpenField 100 Hz IMU exports from tennis sessions.

## What it detects

From the IMU file:
- **Jumps** — flight phase between impacts, with estimated height from airtime (`h = g·t²/8`)
- **Changes of direction** — high lateral acceleration coincident with high yaw rotation
- **Swings** — torso yaw peaks classified as forehand / backhand / serve

Optionally, with an OpenField Cloud API token:
- **Approach & recovery speed** per swing, pulled from 10 Hz GPS data and aligned to the swing timestamps

## Setup

```bash
pip install -r requirements.txt
streamlit run tennis_app.py
```

Files in the project:
- `tennis_app.py` — the Streamlit app
- `openfield_client.py` — Connect API wrapper (Bearer token, region-aware)
- `.streamlit/config.toml` — raises upload limit to 500 MB
- `requirements.txt` — Python dependencies

## OpenField Cloud workflow

1. Upload the IMU CSV as normal — the app detects swings, jumps, and CODs from it.
2. Scroll to **"Approach & recovery speed (from OpenField Cloud GPS)"** at the bottom.
3. Paste your API token, pick your region (AU / EU / US), and click **List activities for this day**.
4. The activity dropdown shows activities from the same day as the IMU file's reference time. Pick the matching one.
5. Click **Load athletes**, pick the athlete (e.g. Tori), then **Pull 10 Hz GPS**.
6. The swings table will be re-rendered with `approach_kph` and `recovery_kph` columns.

Approach speed = max GPS velocity in the 1.5 s before the swing.
Recovery speed = max GPS velocity in the 1.5 s after the swing. Both windows are adjustable in the UI.

### Getting an API token

In OpenField Cloud → Settings → API Tokens → Create. The 'API Token Admin' module must be enabled on the account; if it isn't, contact your Catapult Customer Success rep.

The token is sent only to Catapult's API. It's never stored, logged, or echoed back to the page — Streamlit treats it as a password field.

### Region base URLs

| Region | Base URL |
|---|---|
| AU (APAC) | `https://connect-au.catapultsports.com/api/v6` |
| EU | `https://connect-eu.catapultsports.com/api/v6` |
| US | `https://connect-us.catapultsports.com/api/v6` |

## Tuning notes

Every detection threshold is exposed as a slider. Starting points are calibrated against a 2.7-hour right-handed outdoor session; you'll want to iterate:

- **Too many tiny jumps?** Raise the *Minimum flight duration*. Split-steps register as 100–150 ms hops; real jumps are usually 250+ ms.
- **FH/BH ratio looks off?** Raise the *Swing yaw rate threshold* — lower thresholds let warm-up taps and follow-throughs in.
- **Serve count too low?** Drop the *Serve pitch threshold*. The pitch-up signature is usually clear but varies by serve style.
- **Missing CODs?** Lower the yaw rate threshold; soft turns won't trigger by default.

## Honest limitations

- The IMU doesn't know intent — mishits, practice swings, and shadow swings all count.
- Without video ground truth, counts are estimates. Use consistent thresholds across sessions.
- Indoor sessions have no GPS — the Cloud connector will return an error explaining this.
- 10 Hz GPS smoothes very fast direction changes; a 0.1 s spike won't show up. Approach/recovery values reflect the player's running speed in the seconds around the shot, not racket-head speed.
- Catapult rate-limits the API. Don't hammer it.
