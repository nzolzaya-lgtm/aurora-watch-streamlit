# AuroraWatch — Space Weather

A single-file Streamlit dashboard using live, public NOAA SWPC JSON feeds.
The app includes Kp observations and forecasts, active-primary solar wind and
Bz measurements, GOES X-ray flux and latest reported peaks, an interactive
Plotly aurora globe and pydeck map, local cloud/daylight context, official NOAA messages,
and downloadable normalized readings with source provenance.

## Run on your computer

Use Python 3.12 or 3.14. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Upload to Streamlit Community Cloud

1. Create a **new GitHub repository** for AuroraWatch.
2. Upload `app.py` and `requirements.txt` at the repository root.
3. Include `.streamlit/config.toml` for the matching dark theme if desired.
4. Create a Streamlit app from that repository and choose `app.py` as the entrypoint.
5. Python 3.12 and 3.14 are suitable. No NOAA API key or local data files are needed.

The Python implementation lives entirely in `app.py`; there are no required
local CSS, image, dataset, or helper-module files. Refreshing uses a two-minute
NOAA response cache. Optional cloud/daylight data use a 15-minute cache.
Automatic refresh runs only while the dashboard session is open.
The default Plotly globe also works in browsers without WebGL. Select
"Map · pydeck" for the GPU-rendered CARTO basemap when WebGL is available.

## Scientific interpretation

- NOAA currently supplies some feeds as object records and others as tables;
  both formats are accepted. RTSW records are sorted by timestamp and filtered
  to active primary-spacecraft records; nonzero quality flags are not used as
  valid measurements. Primary spacecraft names come from the feed.
- The newest valid observed/estimated Kp is distinct from predicted Kp.
  This three-hour product cannot supply a measured one-hour Kp trend.
- GOES long-channel `0.1-0.8nm` flux is used for the current X-ray class.
  The latest reported event peak is displayed separately with its timestamp.
- The local aurora result uses NOAA's nearest geographic OVATION grid cell.
  Its probability is **not the probability that a person will see aurora**.
  The feed's observation and forecast-valid times are shown explicitly.
- Kp-to-latitude rules concern geomagnetic latitude, not geographic latitude.
  Ulaanbaatar's geographic latitude alone does not establish aurora visibility.
- Local weather is model output from Open-Meteo. Daylight, clouds, terrain,
  moonlight and light pollution affect viewing. A sun-below-horizon flag does
  not establish complete darkness.
- Solar X-rays, L1 measurements and CME arrival have different propagation
  times. The synchronized chart is not a causal event timeline.
- Feed failures leave a panel unavailable or show labelled last-successful data
  from the current session. Old telemetry receives a warning. No readings or
  forecasts are invented, interpolated or filled with example values.
- Alert issue times do not establish current validity; official text can include
  expiry, cancellation or superseding instructions. Consult NOAA for operations.

## Sources

- NOAA JSON service: https://services.swpc.noaa.gov/
- NOAA Kp: https://www.spaceweather.gov/products/planetary-k-index
- NOAA solar wind: https://www.spaceweather.gov/products/solar-wind
- NOAA X-rays: https://www.spaceweather.gov/products/goes-x-ray-flux
- NOAA aurora model: https://www.spaceweather.gov/products/aurora-30-minute-forecast
- NOAA viewing guide: https://www.spaceweather.gov/content/tips-viewing-aurora
- NOAA scales: https://www.spaceweather.gov/noaa-scales-explanation
- Open-Meteo: https://open-meteo.com/en/docs
- Basemap: CARTO / OpenStreetMap attribution is displayed by the map.

## Checks

```bash
python -m unittest discover -s tests -v
```

Tests cover JSON shapes, primary-spacecraft selection, chronological ordering,
bad-quality and null values, forecast separation, X-ray channels/classes,
one-hour trend tolerance, chart gaps, longitude wrapping, local model lookup,
display-only map thresholds, globe source values, log-axis threshold labels,
unknown scales, and weather time alignment. The application was also checked
against live NOAA feeds on Python 3.14, with Altair imports blocked, plus
city/custom-coordinate changes and complete/partial upstream outages.
Browser checks covered the live readings, globe, city selection, telemetry
charts and official alert text. The cloud test browser did not support the
pydeck WebGL renderer; the default Plotly globe was verified there instead.
