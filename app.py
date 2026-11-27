"""AuroraWatch: a single-file Streamlit dashboard for authentic NOAA SWPC data.

Run: streamlit run app.py
NOAA measurements and model output are never replaced with invented readings.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html import escape
import base64
import json
import math
import sys
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pydeck as pdk
import requests
import streamlit as st
import streamlit.components.v1 as components

BASE_URL = 'https://services.swpc.noaa.gov/'
ENDPOINTS = {
    'kp': 'products/noaa-planetary-k-index-forecast.json',
    'wind': 'json/rtsw/rtsw_wind_1m.json',
    'mag': 'json/rtsw/rtsw_mag_1m.json',
    'xray': 'json/goes/primary/xrays-1-day.json',
    'flares': 'json/goes/primary/xray-flares-latest.json',
    'aurora': 'json/ovation_aurora_latest.json',
    'scales': 'products/noaa-scales.json',
    'alerts': 'products/alerts.json',
}
CITIES = {
    'Ulaanbaatar, Mongolia': (47.9189, 106.9177, 'Asia/Ulaanbaatar'),
    'Tromsø, Norway': (69.6492, 18.9553, 'Europe/Oslo'),
    'Reykjavík, Iceland': (64.1466, -21.9426, 'Atlantic/Reykjavik'),
    'Fairbanks, Alaska': (64.8378, -147.7164, 'America/Anchorage'),
    'Yellowknife, Canada': (62.4540, -114.3718, 'America/Yellowknife'),
    'Rovaniemi, Finland': (66.5039, 25.7294, 'Europe/Helsinki'),
    'Hobart, Australia': (-42.8821, 147.3272, 'Australia/Hobart'),
    'Custom coordinates': (47.9189, 106.9177, 'UTC'),
}
COLORS = {'mint': '#76E4CD', 'gold': '#FFCA79', 'violet': '#ABA1FF', 'red': '#FF8798', 'muted': '#91A4BB'}
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root{color-scheme:dark}html,body,[class*="css"],.stApp{font-family:'DM Sans',sans-serif}.stApp{background:#08111f;color:#e6edf6}
[data-testid="stHeader"]{background:rgba(8,17,31,.9)}[data-testid="stSidebar"]{background:#0c1728;border-right:1px solid #213047}
.block-container{max-width:1550px;padding-top:2rem;padding-bottom:2rem}h1,h2,h3,.brand,.big{font-family:'Space Grotesk',sans-serif}
h1{font-size:2.7rem!important;letter-spacing:-1.4px;font-weight:600!important;line-height:1.1!important}h2{font-size:1.55rem!important;letter-spacing:-.6px}h3{font-size:1.13rem!important}
p,li{font-size:1rem;line-height:1.6}.brand{font-size:1.45rem;font-weight:600;letter-spacing:-.7px;display:flex;align-items:center;gap:10px}.brand svg{color:#76e4cd}.brand-sub{color:#91a4bb;font-size:.875rem;margin:5px 0 26px 38px}
.eyebrow{font-size:.875rem;color:#76e4cd;letter-spacing:2px;text-transform:uppercase;font-weight:600}.hero{display:flex;align-items:center;justify-content:space-between;gap:20px;margin:0 0 23px}.hero p{color:#91a4bb;margin:8px 0 0;max-width:690px}.hero h1{padding:7px 0 0}.hero-orbit{width:100px;height:100px;flex:0 0 100px;border:1px solid #2a3e57;border-radius:50%;position:relative;background:radial-gradient(circle,rgba(255,194,112,.15),transparent 65%)}.hero-orbit:before{content:'';position:absolute;inset:25px;border-radius:50%;background:radial-gradient(circle at 35% 35%,#ffe2a9,#f8aa59 65%,#c87937);box-shadow:0 0 30px #b87b3040}.hero-orbit:after{content:'';position:absolute;inset:10px -10px;border:1px solid #507986;border-radius:50%;transform:rotate(-32deg)}
.status-strip{background:#101f30;border:1px solid #263b50;border-radius:12px;padding:11px 16px;font-size:.9rem;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#a9bdd0;margin:0 0 20px}.status-strip strong{color:#e6edf6;font-weight:500}
[data-testid="stMetric"]{background:linear-gradient(145deg,#132338,#0e1a2d);border:1px solid #283a51;border-radius:14px;padding:18px 18px 14px;min-height:136px}[data-testid="stMetricLabel"] p{font-size:.9rem!important;color:#a2b5c9!important}[data-testid="stMetricValue"]{font-family:'Space Grotesk';font-size:2.1rem!important;letter-spacing:-1px}[data-testid="stMetricDelta"]{font-size:.875rem!important}
.metric-note{font-size:.875rem;color:#91a4bb;line-height:1.5;padding:9px 3px 18px}.section-label{margin:22px 0 4px;color:#91a4bb;font-size:.875rem;letter-spacing:1.8px;text-transform:uppercase}.panel{background:#101e30;border:1px solid #26394f;border-radius:13px;padding:18px;margin:10px 0}.panel h3{margin:0 0 10px;padding:0}.panel p{margin:7px 0;color:#abbcd0}.big{font-size:2.5rem;font-weight:500;letter-spacing:-1.5px;color:#76e4cd;line-height:1.15}.subtle{color:#91a4bb;font-size:.875rem;line-height:1.6}.condition{padding:8px 0;border-bottom:1px solid #25374c;font-size:.95rem;display:flex;justify-content:space-between;gap:15px}.condition:last-child{border:none}.scale{display:flex;align-items:center;gap:11px;padding:10px 0}.scale-code{display:grid;place-items:center;min-width:43px;height:43px;border:1px solid #345147;border-radius:11px;background:#163a32;color:#93e9d6;font:600 1rem 'Space Grotesk'}.scale-code.active{background:#422d22;color:#ffca79;border-color:#825835}
.footer{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;border-top:1px solid #213047;margin-top:35px;padding-top:17px;color:#7f95ad;font-size:.875rem}.source-label{font-size:.875rem;color:#91a4bb;overflow-wrap:anywhere}.stTabs [data-baseweb="tab-list"]{gap:18px;border-bottom:1px solid #26374b;margin-top:12px}.stTabs [data-baseweb="tab"]{font-size:.95rem;height:49px}.stTabs [aria-selected="true"]{color:#76e4cd}.stTabs [data-baseweb="tab-highlight"]{background-color:#76e4cd}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button{border-radius:9px;border-color:#30475e;font-size:.95rem}a{color:#91dcca!important}code{font-size:.875rem!important}label p{font-size:.95rem!important}[data-testid="stCaptionContainer"] p{font-size:.875rem!important;color:#91a4bb}
@media(max-width:700px){.block-container{padding-top:1.3rem}h1{font-size:2rem!important}.hero-orbit{display:none}[data-testid="stMetricValue"]{font-size:1.7rem!important}.hero p{font-size:.95rem}.status-strip{font-size:.875rem}}
</style>"""


def utc_now():
    return pd.Timestamp.now(tz='UTC')


def as_time(value):
    return pd.to_datetime(value, utc=True, errors='coerce')


def stamp(value, zone='UTC', full=False):
    time = as_time(value)
    if pd.isna(time):
        return 'Not available'
    return time.tz_convert(zone).strftime('%d %b %Y · %H:%M %Z' if full else '%H:%M %Z')


def age_text(value, now=None):
    time = as_time(value)
    if pd.isna(time):
        return 'No valid sample'
    age = ((now if now is not None else utc_now()) - time).total_seconds() / 60
    if age < -5:
        return 'Future model time'
    if age < 1:
        return 'Less than 1 min ago'
    if age < 60:
        return f'{int(age)} min ago'
    if age < 1440:
        return f'{age / 60:.1f} h ago'
    return f'{age / 1440:.1f} days ago'


def records_frame(raw):
    if not isinstance(raw, list) or not raw:
        return pd.DataFrame()
    if isinstance(raw[0], dict):
        return pd.DataFrame(raw)
    if isinstance(raw[0], list) and all(isinstance(v, str) for v in raw[0]):
        return pd.DataFrame(raw[1:], columns=raw[0])
    raise ValueError('Unrecognized NOAA record format')


def download_artifact(label, data, filename, mime='text/csv', key=None):
    if sys.platform != 'emscripten':
        st.download_button(label, data, file_name=filename, mime=mime, key=key)
        return
    content = data.encode('utf-8') if isinstance(data, str) else data
    payload = json.dumps({'data': base64.b64encode(content).decode('ascii'), 'filename': filename, 'mime': mime}).replace('</', '<\\/')
    components.html('''<html><body style="margin:0"><button id="save" style="padding:10px 16px;background:#152a3f;color:#dceaf6;border:1px solid #38546d;border-radius:8px;font:15px system-ui;cursor:pointer">'''+escape(label)+'''</button><script>
const f='''+payload+''';document.getElementById('save').onclick=()=>{const bytes=Uint8Array.from(atob(f.data),c=>c.charCodeAt(0));const url=URL.createObjectURL(new Blob([bytes],{type:f.mime}));const a=document.createElement('a');a.href=url;a.download=f.filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);};
</script></body></html>''', height=48, scrolling=False)


def time_frame(raw, numeric=()):
    frame = records_frame(raw)
    if 'time_tag' not in frame:
        return pd.DataFrame(columns=['time', *numeric])
    frame['time'] = as_time(frame['time_tag'])
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors='coerce') if column in frame else float('nan')
    return frame.dropna(subset=['time']).sort_values('time').reset_index(drop=True)


def normalize_kp(raw):
    frame = time_frame(raw, ['kp'])
    if 'observed' not in frame:
        frame['observed'] = 'unknown'
    frame['observed'] = frame['observed'].fillna('unknown').astype(str).str.lower()
    frame.loc[~frame['kp'].between(0, 9), 'kp'] = float('nan')
    return frame


def normalize_solar(raw, kind):
    columns = ['proton_speed', 'proton_density'] if kind == 'wind' else ['bz_gsm', 'bt']
    frame = time_frame(raw, columns)
    if 'active' in frame:
        active = frame['active'].map(lambda value: str(value).lower() in ('true', '1'))
        frame = frame[active].copy()
    if 'overall_quality' in frame:
        quality = pd.to_numeric(frame['overall_quality'], errors='coerce')
        frame.loc[quality.ne(0), columns] = float('nan')
    if kind == 'wind':
        frame.loc[(frame.proton_speed <= 0) | (frame.proton_speed >= 10000), 'proton_speed'] = float('nan')
        frame.loc[(frame.proton_density < 0) | (frame.proton_density >= 100000), 'proton_density'] = float('nan')
    else:
        frame.loc[frame.bz_gsm.abs() >= 10000, 'bz_gsm'] = float('nan')
    return frame.drop_duplicates('time', keep='last').sort_values('time').reset_index(drop=True)


def normalize_xray(raw):
    frame = time_frame(raw, ['flux'])
    if 'energy' not in frame:
        return frame.iloc[0:0]
    frame = frame[frame.energy.eq('0.1-0.8nm')].copy()
    frame.loc[frame.flux <= 0, 'flux'] = float('nan')
    for column in ['electron_contaminaton', 'electron_contamination']:
        if column in frame:
            frame.loc[frame[column].eq(True), 'flux'] = float('nan')
    return frame.drop_duplicates('time', keep='last').sort_values('time').reset_index(drop=True)


def normalize_aurora(raw):
    coordinates = raw.get('coordinates', []) if isinstance(raw, dict) else []
    frame = pd.DataFrame(coordinates, columns=['lon', 'lat', 'prob'])
    for column in frame:
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    frame = frame.dropna()
    frame['lon'] = (frame.lon + 180) % 360 - 180
    return frame[frame.lat.between(-90, 90) & frame.prob.between(0, 100)].reset_index(drop=True)


def latest_sample(frame, column, now=None):
    if frame.empty or column not in frame:
        return None
    limit = (now if now is not None else utc_now()) + pd.Timedelta(minutes=5)
    valid = frame[frame[column].notna() & frame.time.le(limit)].sort_values('time')
    return None if valid.empty else valid.iloc[-1]


def hour_change(frame, column, sample):
    if sample is None or frame.empty:
        return None
    target = sample.time - pd.Timedelta(hours=1)
    past = frame[frame[column].notna() & frame.time.le(target)].sort_values('time')
    if past.empty or target - past.iloc[-1].time > pd.Timedelta(minutes=10):
        return None
    return float(sample[column]) - float(past.iloc[-1][column])


def flux_class(flux):
    try:
        value = float(flux)
    except (TypeError, ValueError):
        return 'Unavailable'
    if not math.isfinite(value) or value <= 0:
        return 'Unavailable'
    for label, scale in [('X', 1e-4), ('M', 1e-5), ('C', 1e-6), ('B', 1e-7), ('A', 1e-8)]:
        if value >= scale:
            return f'{label}{value / scale:.1f}'
    return '<A1.0'


def distances_km(frame, lat, lon):
    dlat = ((frame.lat - lat) / 2).map(math.radians).map(math.sin) ** 2
    dlon = (((frame.lon - lon + 180) % 360 - 180) / 2).map(math.radians).map(math.sin) ** 2
    a = dlat + math.cos(math.radians(lat)) * frame.lat.map(math.radians).map(math.cos) * dlon
    return a.clip(0, 1).map(math.sqrt).map(math.asin) * 12742


def local_aurora(frame, lat, lon, threshold=10):
    if frame.empty:
        return None
    distances = distances_km(frame, lat, lon)
    cell = frame.loc[distances.idxmin()]
    oval = distances[frame.prob.ge(threshold)]
    return {
        'prob': float(cell.prob), 'cell_lat': float(cell.lat), 'cell_lon': float(cell.lon),
        'cell_distance_km': float(distances.min()),
        'oval_distance_km': None if oval.empty else float(oval.min()),
    }


@st.cache_data(ttl=120, max_entries=12, show_spinner=False)
def fetch_json(endpoint):
    url = BASE_URL + endpoint
    response = requests.get(url, timeout=30, headers={'User-Agent': 'AuroraWatch/1.0 educational NOAA SWPC dashboard'})
    response.raise_for_status()
    return {'data': response.json(), 'retrieved_at': utc_now().isoformat(), 'url': url, 'error': None}


def load_feeds():
    def one(pair):
        key, path = pair
        try:
            return key, fetch_json(path)
        except (requests.RequestException, ValueError, OSError) as error:
            return key, {'data': None, 'retrieved_at': None, 'url': BASE_URL + path, 'error': str(error)}
    if sys.platform == 'emscripten':
        return dict(one(pair) for pair in ENDPOINTS.items())
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(one, ENDPOINTS.items()))


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def fetch_weather(lat, lon):
    response = requests.get('https://api.open-meteo.com/v1/forecast', params={
        'latitude': lat, 'longitude': lon, 'hourly': 'cloud_cover,is_day',
        'forecast_days': 2, 'timezone': 'UTC',
    }, timeout=25)
    response.raise_for_status()
    return response.json()


def weather_at(raw, target):
    hourly = raw.get('hourly', {}) if isinstance(raw, dict) else {}
    frame = pd.DataFrame(hourly)
    if frame.empty or 'time' not in frame:
        return None
    frame['time'] = as_time(frame.time)
    distance = (frame.time - target).abs()
    sample = frame.loc[distance.idxmin()]
    if distance.min() > pd.Timedelta(minutes=65):
        return None
    cover = pd.to_numeric(sample.get('cloud_cover'), errors='coerce')
    day = pd.to_numeric(sample.get('is_day'), errors='coerce')
    return {'time': sample.time, 'cloud_cover': None if pd.isna(cover) else float(cover),
            'is_day': None if pd.isna(day) else bool(day)}


def chart_style(fig, height=360):
    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#0d192b',
                      font={'family': 'DM Sans, sans-serif', 'size': 14, 'color': '#a6b8cb'},
                      height=height, margin={'l': 18, 'r': 20, 't': 26, 'b': 18},
                      hovermode='x unified', legend={'orientation': 'h', 'y': 1.13, 'x': 0})
    fig.update_xaxes(gridcolor='#23344a', zeroline=False)
    fig.update_yaxes(gridcolor='#23344a', zeroline=False)
    return fig


def kp_chart(frame):
    fig = go.Figure()
    now = utc_now()
    window = frame[frame.time.between(now - pd.Timedelta(hours=30), now + pd.Timedelta(hours=60))]
    for status, color in [('observed', COLORS['mint']), ('estimated', COLORS['gold']), ('predicted', COLORS['violet'])]:
        part = window[window.observed.eq(status)]
        fig.add_trace(go.Bar(x=part.time, y=part.kp, name=status.title(), marker_color=color,
                             width=2.2 * 3600000, hovertemplate='%{x|%d %b %H:%M} UTC<br>Kp %{y:.2f}<extra>'+status.title()+'</extra>'))
    fig.add_hline(y=5, line_dash='dot', line_color=COLORS['red'], annotation_text='Storm threshold · Kp 5')
    fig.update_layout(barmode='overlay', yaxis={'range': [0, 9.6], 'title': 'Kp'}, xaxis={'title': '3-hour intervals · UTC'})
    return chart_style(fig, 355)


def minute_trace(frame, column, start, end):
    if frame.empty:
        return pd.DataFrame(columns=['time', column])
    part = frame[frame.time.between(start, end)][['time', column]].drop_duplicates('time').set_index('time')
    # Insert unavailable minutes as gaps, never as interpolated measurements.
    grid = pd.date_range(start.floor('min'), end.floor('min'), freq='min', tz='UTC')
    return part.reindex(grid).rename_axis('time').reset_index()


def telemetry_chart(xray, wind, mag, hours):
    end = utc_now().floor('min')
    start = end - pd.Timedelta(hours=hours)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=.09,
                        subplot_titles=['GOES long-channel X-ray flux', 'L1 solar-wind speed', 'Interplanetary magnetic field · Bz GSM'])
    for row, frame, column, title, color in [
        (1, xray, 'flux', 'X-ray flux', COLORS['gold']),
        (2, wind, 'proton_speed', 'Solar-wind speed', COLORS['mint']),
        (3, mag, 'bz_gsm', 'Bz GSM', COLORS['violet']),
    ]:
        part = minute_trace(frame, column, start, end)
        fig.add_trace(go.Scatter(x=part.time, y=part[column], name=title, mode='lines',
                                line={'color': color, 'width': 1.8}, connectgaps=False), row=row, col=1)
    fig.update_yaxes(type='log', title_text='W/m²', range=[-9, -3], row=1, col=1)
    fig.add_hline(y=1e-5, line_dash='dot', line_color=COLORS['gold'], annotation_text='M1', row=1, col=1)
    fig.add_hline(y=1e-4, line_dash='dot', line_color=COLORS['red'], annotation_text='X1', row=1, col=1)
    # Plotly annotation coordinates on a log axis use the logarithm; shape
    # coordinates retain the source flux units.
    for annotation in fig.layout.annotations:
        if annotation.text in ('M1', 'X1'):
            annotation.y = -5 if annotation.text == 'M1' else -4
    fig.update_yaxes(title_text='km/s', row=2, col=1)
    fig.update_yaxes(title_text='nT', row=3, col=1)
    fig.add_hline(y=0, line_dash='dot', line_color='#8197b2', row=3, col=1)
    fig.update_xaxes(range=[start, end], tickformat='%H:%M', title_text='UTC', row=3, col=1)
    fig.update_layout(showlegend=False)
    fig.update_annotations(font={'size': 14, 'color': '#afc2d6'})
    return chart_style(fig, 720)


def aurora_deck(frame, lat, lon, threshold, view):
    visible = frame[frame.prob.ge(threshold)].copy()
    visible['color'] = visible.prob.map(lambda p: [int(75 + p * 1.7), int(230 - p * 1.2), int(200 - p * 1.5), 175])
    visible['site'] = 'OVATION model cell'
    visible['detail'] = visible.prob.map(lambda p: f'{p:.0f}% model probability · not a personal viewing chance')
    if view == 'Northern oval':
        visible = visible[visible.lat.ge(0)]
        center = pdk.ViewState(latitude=64, longitude=lon, zoom=1.5, pitch=12)
    elif view == 'Southern oval':
        visible = visible[visible.lat.le(0)]
        center = pdk.ViewState(latitude=-64, longitude=lon, zoom=1.5, pitch=12)
    elif view == 'Near my location':
        center = pdk.ViewState(latitude=lat, longitude=lon, zoom=3.0, pitch=20)
    else:
        center = pdk.ViewState(latitude=25, longitude=lon, zoom=.6, pitch=0)
    marker = [{'lon': lon, 'lat': lat, 'site': 'Selected viewing location', 'detail': f'{lat:.3f}°, {lon:.3f}°'}]
    return pdk.Deck(map_provider='carto', map_style='https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',
        initial_view_state=center,
        layers=[
            pdk.Layer('ScatterplotLayer', visible, get_position='[lon, lat]', get_fill_color='color',
                      get_radius=42000, radius_min_pixels=1, pickable=True, opacity=.8),
            pdk.Layer('ScatterplotLayer', marker, get_position='[lon, lat]', get_fill_color=[255, 221, 156, 255],
                      get_radius=35000, radius_min_pixels=6, stroked=True, get_line_color=[255, 255, 255],
                      line_width_min_pixels=2, pickable=True),
        ], tooltip={'html': '<b>{site}</b><br/>{detail}', 'style': {'backgroundColor': '#13263b', 'color': '#e6edf6'}})


def aurora_globe(frame, lat, lon, threshold, view):
    visible = frame[frame.prob.ge(threshold)].copy()
    if view == 'Northern oval':
        visible = visible[visible.lat.ge(0)]
        rotation_lat = 65
    elif view == 'Southern oval':
        visible = visible[visible.lat.le(0)]
        rotation_lat = -65
    else:
        rotation_lat = lat if view == 'Near my location' else 20
    colorscale = [[0, '#4bceb7'], [.5, '#aad69c'], [1, '#ffc26b']]
    fig = go.Figure(go.Scattergeo(
        lon=visible.lon, lat=visible.lat, mode='markers', name='OVATION cells',
        marker={'size': 4, 'color': visible.prob, 'cmin': 0, 'cmax': 100,
                'colorscale': colorscale, 'opacity': .85,
                'colorbar': {'title': {'text': 'Model %'}, 'len': .65, 'thickness': 12}},
        customdata=visible.prob,
        hovertemplate='%{lat:.0f}°, %{lon:.0f}°<br>OVATION %{customdata:.0f}%<extra>Model cell</extra>',
    ))
    fig.add_trace(go.Scattergeo(lon=[lon], lat=[lat], mode='markers', name='Your location',
        marker={'size': 10, 'color': '#ffe2a0', 'line': {'color': '#ffffff', 'width': 2}},
        hovertemplate='Your location<br>%{lat:.3f}°, %{lon:.3f}°<extra></extra>'))
    fig.update_geos(projection_type='orthographic', projection_rotation_lon=lon,
        projection_rotation_lat=rotation_lat, showland=True, landcolor='#243c50',
        showocean=True, oceancolor='#0c2033', showcoastlines=True, coastlinecolor='#658294',
        showcountries=True, countrycolor='#38576b', bgcolor='rgba(0,0,0,0)',
        lataxis={'showgrid': True, 'gridcolor': '#294659', 'dtick': 30},
        lonaxis={'showgrid': True, 'gridcolor': '#294659', 'dtick': 30})
    chart_style(fig, 540)
    fig.update_layout(showlegend=False, margin={'l': 5, 'r': 25, 't': 5, 'b': 5}, hovermode='closest')
    return fig


def current_scale(raw, scale):
    current = raw.get('0', {}) if isinstance(raw, dict) else {}
    item = current.get(scale, {})
    value = item.get('Scale')
    return (None if value is None else str(value), item.get('Text') or 'Not reported')


def render_scales(raw):
    for column, code, title in zip(st.columns(3), ['G', 'R', 'S'], ['Geomagnetic storm', 'Radio blackout', 'Solar radiation storm']):
        value, text = current_scale(raw, code)
        label = code + value if value is not None else code + '—'
        active = ' active' if value not in (None, '0') else ''
        column.markdown(f'<div class="panel"><div class="scale"><div class="scale-code{active}">{label}</div><div><strong>{title}</strong><br><span class="subtle">{escape(text.title())}</span></div></div></div>', unsafe_allow_html=True)
    current = raw.get('0', {}) if isinstance(raw, dict) else {}
    time = as_time(str(current.get('DateStamp', ''))+'T'+str(current.get('TimeStamp', '')))
    st.caption('NOAA scale report: '+stamp(time, full=True))
    if pd.notna(time) and utc_now() - time > pd.Timedelta(minutes=30):
        st.warning('The NOAA scale report is more than 30 minutes old. Its reported levels may no longer describe current conditions.')


def render_local(frame, raw, lat, lon, label, zone, weather_enabled, compact=False):
    result = local_aurora(frame, lat, lon)
    forecast_time = as_time(raw.get('Forecast Time')) if isinstance(raw, dict) else pd.NaT
    observation_time = as_time(raw.get('Observation Time')) if isinstance(raw, dict) else pd.NaT
    st.markdown(f'### {escape(label)}')
    st.caption(f'{lat:.3f}°, {lon:.3f}° geographic coordinates')
    if result is None:
        st.info('The aurora model is unavailable. No local estimate can be calculated.')
        return
    if pd.isna(observation_time) or utc_now() - observation_time > pd.Timedelta(minutes=30):
        st.warning('The aurora input is old or undated. Treat this as outdated model output.')
    st.markdown(f'<div class="panel"><div class="subtle">OVATION model probability · nearest grid cell</div><div class="big">{result["prob"]:.0f}%</div><p>This describes modelled aurora at that cell, not your chance of seeing it from the ground.</p></div>', unsafe_allow_html=True)
    distance = result['oval_distance_km']
    if distance is not None:
        message = 'Your nearest grid cell is within the ≥10% model oval.' if result['prob'] >= 10 else f'The nearest ≥10% model cell is approximately {distance:,.0f} km away.'
        st.write(message)
    st.caption('Model valid '+stamp(forecast_time, zone, True)+f' · nearest cell {result["cell_distance_km"]:.0f} km from your pin.')
    if weather_enabled:
        try:
            weather = weather_at(fetch_weather(round(lat, 3), round(lon, 3)), forecast_time if pd.notna(forecast_time) else utc_now())
        except (requests.RequestException, OSError, ValueError, KeyError):
            weather = None
        if weather:
            day = weather['is_day']
            light = 'Sun above horizon' if day is True else 'Sun below horizon' if day is False else 'Not reported'
            cloud = weather['cloud_cover']
            cloud_text = f'{cloud:.0f}% forecast' if cloud is not None else 'Not reported'
            st.markdown(f'<div class="panel"><div class="condition"><span>Daylight check</span><strong>{light}</strong></div><div class="condition"><span>Cloud cover</span><strong>{cloud_text}</strong></div></div>', unsafe_allow_html=True)
            st.caption('Open-Meteo model hour: '+stamp(weather['time'], zone, True)+'. Below the horizon does not necessarily mean fully dark.')
        else:
            st.info('Local cloud and daylight data are unavailable. Aurora model output is shown independently.')
    if not compact:
        with st.expander('How to read this local estimate'):
            st.write('The pin is matched to the nearest geographic cell in NOAA’s OVATION grid. The model forecast time is taken directly from the feed; its lead time is not fixed at 30 minutes. Cloud, daylight, moonlight, terrain and city lights affect actual visibility. Aurora can sometimes be seen toward the horizon from outside the model oval.')
            st.write('Kp is a planetary geomagnetic index. Its rough auroral-latitude relationship uses geomagnetic latitude. Ulaanbaatar’s 47.9° geographic latitude cannot be substituted into that relationship. This dashboard therefore does not turn Kp into an unsupported yes/no promise for a city.')


def render_alerts(raw):
    frame = records_frame(raw)
    if frame.empty or 'issue_datetime' not in frame or 'message' not in frame:
        st.info('No alert messages are available from this feed.')
        return
    frame['issued'] = as_time(frame.issue_datetime)
    frame = frame.dropna(subset=['issued']).sort_values('issued', ascending=False)
    kind = st.selectbox('Message category', ['All messages', 'Watch', 'Warning', 'Alert', 'Summary'], key='alert_category')
    days = st.slider('Issued within the last … days', 1, 30, 7, key='alert_days')
    recent = frame[frame.issued.ge(utc_now() - pd.Timedelta(days=days))]
    if kind != 'All messages':
        recent = recent[recent.message.str.contains(kind.upper()+':', regex=False, na=False)]
    st.caption('Official message archive · issue time is not an expiry time. Older warnings may have ended or been superseded; check the full text.')
    if recent.empty:
        st.info('No messages match this category and time window. This does not itself indicate quiet conditions.')
    for _, row in recent.head(30).iterrows():
        lines = str(row.message).splitlines()
        title = next((line.strip() for line in lines if any(line.strip().startswith(k+':') for k in ['WATCH', 'WARNING', 'ALERT', 'SUMMARY', 'CONTINUED WARNING', 'CANCEL WARNING'])), str(row.get('product_id', 'NOAA message')))
        with st.expander(stamp(row.issued, full=True)+' · '+title[:120]):
            st.text(str(row.message))


def render_dashboard(location, weather_enabled, hours, map_view, threshold):
    lat, lon, zone, label = location
    with st.spinner('Checking NOAA’s published feeds…'):
        feeds = load_feeds()
    previous = st.session_state.setdefault('last_good_feeds', {})
    cached_keys = []
    for key, item in feeds.items():
        if item['error'] is None and item['data'] is not None:
            previous[key] = item
        elif key in previous:
            feeds[key] = {**previous[key], 'error': item['error']}
            cached_keys.append(key)
    errors = [key for key, item in feeds.items() if item['error']]
    raw = {key: item['data'] for key, item in feeds.items()}
    normalized = {}
    parsers = {'kp': normalize_kp, 'wind': lambda data: normalize_solar(data, 'wind'),
               'mag': lambda data: normalize_solar(data, 'mag'), 'xray': normalize_xray, 'aurora': normalize_aurora}
    for key, parser in parsers.items():
        try:
            normalized[key] = parser(raw[key])
        except (ValueError, KeyError, TypeError) as error:
            normalized[key] = parser(None)
            feeds[key]['error'] = 'The response format could not be interpreted: '+str(error)
            if key not in errors:
                errors.append(key)
    kp, wind, mag, xray, aurora = [normalized[key] for key in ['kp', 'wind', 'mag', 'xray', 'aurora']]
    success = len(ENDPOINTS) - len(errors)
    fetched = [as_time(item['retrieved_at']) for item in feeds.values() if item['retrieved_at']]
    checked = max(fetched) if fetched else pd.NaT
    status = f'{success}/{len(ENDPOINTS)} NOAA feeds available'
    st.markdown(f'<div class="status-strip"><span><strong>{status}</strong> · 2-minute data cache</span><span>Last retrieved {stamp(checked)} · chart times UTC</span></div>', unsafe_allow_html=True)
    if errors:
        st.warning('Feed issue: '+', '.join(errors)+'. Other panels remain available.'+(' Last successful data retained for: '+', '.join(cached_keys)+'.' if cached_keys else ''))
    kp_now = latest_sample(kp[kp.observed.isin(['observed', 'estimated'])], 'kp')
    speed_now, bz_now, flux_now = latest_sample(wind, 'proton_speed'), latest_sample(mag, 'bz_gsm'), latest_sample(xray, 'flux')
    cards = st.columns(4)
    kp_value = f'{float(kp_now.kp):.2f}' if kp_now is not None else 'Unavailable'
    cards[0].metric('Planetary Kp · 3-hour index', kp_value)
    speed_delta = hour_change(wind, 'proton_speed', speed_now)
    cards[1].metric('Solar-wind speed', f'{float(speed_now.proton_speed):.0f} km/s' if speed_now is not None else 'Unavailable',
                    f'{speed_delta:+.0f} km/s · 1 h' if speed_delta is not None else '1 h trend unavailable', delta_color='off')
    bz_delta = hour_change(mag, 'bz_gsm', bz_now)
    cards[2].metric('Magnetic field · Bz', f'{float(bz_now.bz_gsm):+.1f} nT' if bz_now is not None else 'Unavailable',
                    f'{bz_delta:+.1f} nT · 1 h' if bz_delta is not None else '1 h trend unavailable', delta_color='off')
    flux_delta = hour_change(xray, 'flux', flux_now)
    old_flux = float(flux_now.flux) - flux_delta if flux_now is not None and flux_delta is not None else None
    cards[3].metric('GOES X-ray level', flux_class(flux_now.flux if flux_now is not None else None),
                    f'{flux_delta / old_flux:+.0%} flux · 1 h' if old_flux is not None and old_flux > 0 else '1 h trend unavailable', delta_color='off')
    notes = [
        (f'{str(kp_now.observed).title()} · {stamp(kp_now.time)} · {age_text(kp_now.time)}' if kp_now is not None else 'No valid observed or estimated Kp'),
        (f'{speed_now.get("source", "NOAA active primary")} · {age_text(speed_now.time)}' if speed_now is not None else 'No valid primary-spacecraft sample'),
        (f'{"Southward" if bz_now.bz_gsm < 0 else "Northward"} · {age_text(bz_now.time)}' if bz_now is not None else 'No valid magnetic-field sample'),
        (f'GOES-{flux_now.get("satellite", "primary")} · {age_text(flux_now.time)}' if flux_now is not None else 'Long channel · 0.1–0.8 nm'),
    ]
    for column, note in zip(cards, notes):
        column.markdown('<div class="metric-note">'+escape(note)+'</div>', unsafe_allow_html=True)
    for name, sample in [('Solar wind', speed_now), ('Bz', bz_now), ('X-ray', flux_now)]:
        if sample is not None and utc_now() - sample.time > pd.Timedelta(minutes=15):
            st.warning(f'{name} is showing an old sample ({age_text(sample.time)}). It is not a current live reading.')
    overview, local_tab, telemetry_tab, alerts_tab, sources_tab = st.tabs(['Overview', 'Aurora near you', 'Solar telemetry', 'NOAA alerts', 'Data & sources'])
    with overview:
        render_scales(raw['scales'])
        left, right = st.columns([1.7, 1], gap='large')
        with left:
            st.markdown('### Geomagnetic conditions & outlook')
            st.caption('Measured, estimated and predicted Kp stay separate.')
            if kp.kp.notna().any():
                st.plotly_chart(kp_chart(kp), use_container_width=True, key='kp_overview', config={'displaylogo': False})
            else:
                st.info('Kp measurements and forecast are unavailable.')
        with right:
            render_local(aurora, raw['aurora'], lat, lon, label, zone, weather_enabled, compact=True)
        st.markdown('### Latest reported X-ray peak')
        flares = records_frame(raw['flares'])
        if not flares.empty and 'max_time' in flares:
            flares['peak_time'] = as_time(flares.max_time)
            flares = flares.dropna(subset=['peak_time']).sort_values('peak_time')
            if not flares.empty:
                event = flares.iloc[-1]
                st.write(f'**{event.get("max_class", "Not classified")}** · Peak {stamp(event.peak_time, full=True)} · GOES-{event.get("satellite", "primary")}')
                st.caption('Latest peak reported by NOAA; this is distinct from the current X-ray level above. A flare seen at the Sun does not imply an Earth-directed CME or an aurora at your location.')
        else:
            st.info('The latest flare-event record is unavailable.')
    with local_tab:
        st.markdown('### The aurora oval, in context')
        forecast = raw['aurora'].get('Forecast Time') if isinstance(raw['aurora'], dict) else None
        st.caption('NOAA OVATION · valid '+stamp(forecast, zone, True)+f' · map displays cells ≥{threshold}%')
        if not aurora.empty:
            renderer = st.radio('Aurora display', ['Globe · Plotly', 'Map · pydeck'], horizontal=True, key='aurora_renderer')
            if renderer == 'Map · pydeck':
                st.pydeck_chart(aurora_deck(aurora, lat, lon, threshold, map_view), use_container_width=True, height=540)
                st.caption('The pydeck map requires WebGL. If it remains blank in your browser, switch to the globe view.')
            else:
                st.plotly_chart(aurora_globe(aurora, lat, lon, threshold, map_view), use_container_width=True,
                                key='aurora_globe', config={'displaylogo': False})
            st.caption('Mint → amber: increasing model probability. Gold pin: your location. Drag the globe to rotate, or pan the map; hover to inspect cells. The threshold only changes which cells are drawn.')
        else:
            st.info('The aurora grid could not be loaded.')
        render_local(aurora, raw['aurora'], lat, lon, label, zone, weather_enabled)
    with telemetry_tab:
        st.markdown('### Follow the signals')
        st.caption(f'Last {hours} hours · linked UTC timeline · hover to inspect · drag to zoom · missing minutes stay as gaps')
        st.plotly_chart(telemetry_chart(xray, wind, mag, hours), use_container_width=True,
                        key='telemetry', config={'displaylogo': False, 'scrollZoom': False})
        st.info('These panels align measurement times. X-rays reach Earth in minutes; L1 solar-wind measurements and CME travel have different delays. Aligned peaks alone do not establish that one event caused another.')
        st.write('**Bz below zero** is a southward interplanetary field, which can favor coupling with Earth’s magnetic field. It is one factor among several, not a standalone aurora forecast.')
        for title, frame, columns in [('Solar wind', wind, ['proton_speed', 'proton_density']), ('Magnetic field', mag, ['bz_gsm', 'bt']), ('GOES X-ray', xray, ['flux']), ('Kp', kp, ['kp', 'observed'])]:
            with st.expander(title+' · inspect and download readings'):
                shown = frame[['time', *columns]].copy()
                st.dataframe(shown.tail(300), hide_index=True, use_container_width=True)
                download_artifact('Download '+title+' CSV', shown.to_csv(index=False), 'AuroraWatch_'+title.lower().replace(' ', '_')+'.csv', key='export_'+title)
    with alerts_tab:
        st.markdown('### NOAA space weather scales')
        render_scales(raw['scales'])
        st.markdown('### Official messages')
        render_alerts(raw['alerts'])
        st.link_button('Open NOAA’s current alerts and warnings', 'https://www.spaceweather.gov/products/alerts-watches-and-warnings')
    with sources_tab:
        st.markdown('### Live sources. Visible provenance.')
        st.write('NOAA SWPC publishes these public JSON feeds without an API key. The dashboard caches responses for two minutes, selects active primary-spacecraft records, sorts by measurement time, and leaves unavailable readings as gaps. Feed availability and measurement age are separate checks.')
        provenance = []
        sample_times = {'kp': kp_now, 'wind': speed_now, 'mag': bz_now, 'xray': flux_now}
        for key, item in feeds.items():
            sample = sample_times.get(key)
            provenance.append({'Feed': key, 'Retrieval status': 'Cached after error' if key in cached_keys else 'Unavailable' if item['error'] else 'Fetched',
                'Retrieved UTC': item['retrieved_at'], 'Latest valid sample UTC': sample.time.isoformat() if sample is not None else None, 'Detail': item['error'], 'URL': item['url']})
        st.dataframe(pd.DataFrame(provenance), hide_index=True, use_container_width=True)
        download_artifact('Download source manifest', json.dumps(provenance, indent=2), 'AuroraWatch_sources.json', 'application/json')
        st.markdown('**What the dashboard does and does not measure**')
        st.write('Kp uses three-hour intervals; it has no measured one-hour trend in this feed. Wind, Bz and X-ray trends compare valid readings about one hour apart. The X-ray card classifies the current long-channel flux; the reported flare peak is shown separately. OVATION probabilities describe model output at geographic grid cells, not personal ground-viewing probabilities.')
        st.write('Local cloud and daylight checks are optional Open-Meteo forecasts, cached for 15 minutes. They are labelled independently of NOAA observations. The model’s forecast-valid time comes directly from NOAA and may differ from a fixed 30-minute lead.')
        st.link_button('NOAA aurora viewing guide', 'https://www.spaceweather.gov/content/tips-viewing-aurora')
        st.link_button('NOAA OVATION product', 'https://www.spaceweather.gov/products/aurora-30-minute-forecast')
        st.link_button('Open-Meteo weather documentation', 'https://open-meteo.com/en/docs')
        st.caption('This is an educational data dashboard. Official NOAA products remain the source for operational space-weather warnings.')


def main():
    st.set_page_config(page_title='AuroraWatch · Space Weather', page_icon='☀', layout='wide', initial_sidebar_state='expanded')
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('<div class="brand"><svg width="28" height="28" viewBox="0 0 28 28" fill="none"><circle cx="14" cy="14" r="5" stroke="currentColor" stroke-width="1.7"/><ellipse cx="14" cy="14" rx="13" ry="6" transform="rotate(-35 14 14)" stroke="currentColor" stroke-width="1.2"/></svg>AuroraWatch</div><div class="brand-sub">SPACE WEATHER OBSERVATORY</div>', unsafe_allow_html=True)
        choice = st.selectbox('Your viewing location', list(CITIES), key='city')
        lat, lon, zone = CITIES[choice]
        label = choice
        if choice == 'Custom coordinates':
            lat = st.number_input('Latitude · north positive', -90.0, 90.0, 47.9189, format='%.4f', key='custom_lat')
            lon = st.number_input('Longitude · east positive', -180.0, 180.0, 106.9177, format='%.4f', key='custom_lon')
            zone = st.selectbox('Display time zone', ['UTC', 'Asia/Ulaanbaatar', 'Europe/Oslo', 'America/Anchorage'], key='custom_zone')
            label = 'Your selected location'
        st.caption('Local time: '+utc_now().tz_convert(zone).strftime('%d %b · %H:%M %Z'))
        weather_enabled = st.checkbox('Check local clouds & daylight', value=True, key='weather_enabled')
        st.divider()
        hours = st.select_slider('Telemetry window', [6, 12, 24], value=12, format_func=lambda value:f'{value} hours', key='hours')
        map_view = st.selectbox('Aurora map view', ['Northern oval', 'Southern oval', 'Near my location', 'Global'], key='map_view')
        threshold = st.slider('Draw model cells from … %', 5, 80, 10, 5, key='map_threshold')
        st.divider()
        auto = st.checkbox('Refresh every 2 minutes', value=False, key='auto_refresh')
        st.button('Refresh dashboard', use_container_width=True, key='refresh')
        st.caption('Responses are shared through a 2-minute cache. Refreshing sooner reuses those responses.')
        st.markdown('<div class="panel"><div class="eyebrow">Powered by real data</div><p>NOAA Space Weather Prediction Center</p><div class="subtle">Measurements, model forecasts and official messages stay clearly labelled.</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="hero"><div><div class="eyebrow">A window into space weather</div><h1>Solar activity.<br>Aurora possibilities.</h1><p>Follow the Sun’s signals, explore the aurora oval, and see what the latest data means for your location.</p></div><div class="hero-orbit" aria-hidden="true"></div></div>', unsafe_allow_html=True)
    location = (lat, lon, zone, label)
    if auto:
        st.fragment(run_every=120)(render_dashboard)(location, weather_enabled, hours, map_view, threshold)
    else:
        render_dashboard(location, weather_enabled, hours, map_view, threshold)
    st.markdown('<div class="footer"><span>AuroraWatch · Stay curious. Read the signals.</span><span>NOAA SWPC · Open-Meteo · All telemetry timestamps UTC</span></div>', unsafe_allow_html=True)


if __name__ == '__main__':
    main()
