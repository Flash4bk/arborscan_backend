"""Explicit conditions lookup by position and optional capture time; independent of analysis and report reads.

Only fixed provider URLs, no secret in a response or an exception. SoilGrids
REST is paused: use the same provider's documented WCS nearest-cell service.
Caches are bounded, process-local and account-scoped; no report is mutated.
"""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
from threading import Lock
import time

import requests
from PIL import Image, UnidentifiedImageError
from fastapi import APIRouter, Depends, HTTPException, Query, Response

from .corrections_api import current_user
from .environment_snapshot import finite, point, WEATHER_FIELDS, SOIL_FIELDS, SOIL_DEPTHS

router = APIRouter(prefix='/v4/environment', tags=['survey environment'])
WEATHER_URL = 'https://api.openweathermap.org/data/2.5/weather'
WEATHER_HISTORY_URL = 'https://archive-api.open-meteo.com/v1/archive'
WEATHER_CAPTURE_WINDOW = timedelta(hours=1)
SOIL_URL = 'https://maps.isric.org/mapserv'
POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix='environment-provider')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class ProviderFailure(Exception):
    def __init__(self, reason):
        self.reason = reason


def provider_bytes(url, params, get=requests.get):
    # Do not pass exception text/URLs to callers: OpenWeather's key is a query
    # parameter. No automatic redirects, retries or disabling of TLS checks.
    start = time.monotonic()
    try:
        with get(url, params=params, timeout=(2, 4), allow_redirects=False, stream=True) as response:
            if response.status_code in (401, 403):
                raise ProviderFailure('provider_authentication')
            if response.status_code == 429:
                raise ProviderFailure('provider_rate_limited')
            if response.status_code != 200:
                raise ProviderFailure('provider_unavailable')
            chunks, size = [], 0
            for chunk in response.iter_content(16384):
                size += len(chunk)
                if size > 65536:
                    raise ProviderFailure('provider_invalid_response')
                if time.monotonic() - start > 6:
                    raise ProviderFailure('provider_timeout')
                chunks.append(chunk)
            return b''.join(chunks)
    except requests.Timeout:
        raise ProviderFailure('provider_timeout') from None
    except requests.RequestException:
        raise ProviderFailure('provider_unavailable') from None


def weather_values(raw):
    try:
        data = json.loads(raw)
        main, wind = data.get('main', {}), data.get('wind', {})
        values = dict(zip(WEATHER_FIELDS, [main.get('temp'), wind.get('speed'),
            wind.get('gust'), wind.get('deg'), main.get('pressure'), main.get('humidity')]))
        measured_at = finite(data['dt'], 0)
        at = datetime.fromtimestamp(measured_at, timezone.utc).isoformat()
        for key, value in values.items():
            if value is not None:
                finite(value, *WEATHER_FIELDS[key])
        if not any(v is not None for v in values.values()):
            raise ValueError()
        return values, at
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError):
        raise ProviderFailure('provider_invalid_response') from None


def soil_value(raw, name):
    try:
        with Image.open(BytesIO(raw)) as image:
            if image.format != 'TIFF' or image.size != (3, 3) or image.mode not in ('I', 'I;16', 'I;16S'):
                raise ValueError()
            value = image.getpixel((1, 1))
            nodata = image.tag_v2.get(42113)
            if value == -32768 or nodata is not None and value == float(nodata):
                return None
            unit, maximum = SOIL_FIELDS[name]
            # ISRIC table: clay/sand/silt g/kg -> %, soc dg/kg -> g/kg,
            # phh2o pH*10 -> pH. All five stored integers divide by ten.
            converted = finite(value, 0) / 10
            finite(converted, 0, maximum)
            return {'name': name, 'value': converted, 'unit': unit,
                    'depth_cm': [0, 5], 'q05': None, 'q95': None}
    except (ValueError, TypeError, KeyError, OSError, UnidentifiedImageError, Image.DecompressionBombError):
        raise ProviderFailure('provider_invalid_response') from None


def fetch_weather(lat, lon, key, get=requests.get):
    raw = provider_bytes(WEATHER_URL, {'lat': lat, 'lon': lon, 'appid': key,
                                     'units': 'metric', 'lang': 'ru'}, get)
    return weather_values(raw)


ARCHIVE_FIELDS = {
    'temperature_c': ('temperature_2m', '°C'),
    'wind_speed_m_s': ('wind_speed_10m', 'm/s'),
    'wind_gust_m_s': ('wind_gusts_10m', 'm/s'),
    'wind_direction_deg': ('wind_direction_10m', '°'),
    'pressure_hpa': ('pressure_msl', 'hPa'),
    'relative_humidity_pct': ('relative_humidity_2m', '%'),
}


def fetch_historical_weather(lat, lon, at, get=requests.get):
    """Use one UTC hourly record for air and soil, without sending any account key."""
    hour = at.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    day = hour.date().isoformat()
    names = [name for name, _ in ARCHIVE_FIELDS.values()]
    for lo, hi in SOIL_DEPTHS:
        names.extend([f'soil_moisture_{lo}_to_{hi}cm', f'soil_temperature_{lo}_to_{hi}cm'])
    raw = provider_bytes(WEATHER_HISTORY_URL, {
        'latitude': lat, 'longitude': lon, 'start_date': day, 'end_date': day,
        'timezone': 'UTC', 'wind_speed_unit': 'ms', 'hourly': ','.join(names),
    }, get)
    try:
        data = json.loads(raw)
        grid = point({'lat': data['latitude'], 'lon': data['longitude']})
        hourly, units = data['hourly'], data['hourly_units']
        times = hourly['time']
        if data['utc_offset_seconds'] != 0 or units['time'] != 'iso8601' or not isinstance(times, list):
            raise ValueError()
        stamp = hour.strftime('%Y-%m-%dT%H:00')
        if stamp not in times:
            raise ProviderFailure('no_coverage')
        if times.count(stamp) != 1:
            raise ValueError()
        index = times.index(stamp)

        def sample(name, unit, bounds):
            if name not in hourly:
                return None
            series = hourly[name]
            if units[name] != unit or not isinstance(series, list) or len(series) != len(times):
                raise ValueError()
            value = series[index]
            return None if value is None else finite(value, *bounds)

        values = {key: sample(name, unit, WEATHER_FIELDS[key])
                  for key, (name, unit) in ARCHIVE_FIELDS.items()}
        layers = [
            {'depth_cm': [lo, hi],
             'moisture_m3_m3': sample(f'soil_moisture_{lo}_to_{hi}cm', 'm³/m³', (0, 1)),
             'temperature_c': sample(f'soil_temperature_{lo}_to_{hi}cm', '°C', (-100, 100))}
            for lo, hi in SOIL_DEPTHS
        ]
        readings = list(values.values()) + [
            layer[k] for layer in layers for k in ('moisture_m3_m3', 'temperature_c')]
        if all(v is None for v in readings):
            raise ProviderFailure('no_coverage')
        partial = None in readings
        return dict(value=values, data_at=hour.isoformat(), grid_point=grid, soil_layers=layers,
                    status='partial' if partial else 'ok', reason='partial_data' if partial else None)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError):
        raise ProviderFailure('provider_invalid_response') from None


def fetch_soil(lat, lon, name, get=requests.get):
    # Three output pixels place the centre pixel at exactly the requested
    # position. Reprojection uses NEAREST; no neighbouring-cell imputation.
    params = {'map': f'/map/{name}.map', 'SERVICE': 'WCS', 'VERSION': '1.0.0',
              'REQUEST': 'GetCoverage', 'COVERAGE': f'{name}_0-5cm_mean',
              'CRS': 'EPSG:4326', 'RESPONSE_CRS': 'EPSG:4326',
              'BBOX': f'{lon - .002},{lat - .002},{lon + .002},{lat + .002}',
              'WIDTH': 3, 'HEIGHT': 3, 'FORMAT': 'GEOTIFF_INT16', 'INTERPOLATION': 'NEAREST'}
    return soil_value(provider_bytes(SOIL_URL, params, get), name)


def envelope(kind, lat, lon, at=None, historical=False):
    weather = kind == 'weather'
    result = {'value': None, 'source': 'OpenWeather' if weather else 'SoilGrids',
        'retrieved_at': utc_now(), 'data_at': None,
        'kind': 'current' if weather else 'modelled_grid',
        'request_point': {'lat': lat, 'lon': lon}, 'status': 'unavailable',
        'reason': None, 'cached': False,
        'attribution': ('OpenWeather https://openweathermap.org/' if weather else
            'ISRIC — World Soil Information; SoilGrids 2.0, CC BY 4.0; '
            'Poggio et al. (2021), https://doi.org/10.5194/soil-7-217-2021'),
        'limitations': (['Текущие условия по точке запроса; это не погода на момент съёмки старого фото.',
            'Данные провайдера объединяют модели, наблюдения и спутниковые данные; не измерение у дерева.']
            if weather else ['Сетка 250 м, модельная оценка слоя 0–5 см; не проба почвы у корня.',
                'Интервал неопределённости 90% у источника существует, но в этом запросе не получен.',
                'Дата отбора пробы и дата обновления конкретной ячейки неизвестны.',
                'Не определяет состояние корней, несущую способность или устойчивость дерева.'])}
    if weather:
        result['units'] = 'C_m/s_degrees_hPa_percent'
        if at is not None:
            result['request_at'] = at.isoformat()
            result['limitations'] = [
                'Значения OpenWeather для запрошенного места и времени.',
                'Скорость и порывы относятся к данным источника, ветер у кроны не измерялся.',
            ]
        if historical:
            result.update(kind='historical', source='Open-Meteo',
                attribution='Open-Meteo https://open-meteo.com/ · CC BY 4.0 · почасовой архив',
                limitations=[
                    'Модельная оценка для ячейки на начало часа съёмки по UTC. Ветер на высоте 10 м.',
                    'Влажность почвы — объёмная доля воды. Устойчивость дерева по ней не определяется.',
                ])
    else:
        result.update(dataset_version='2.0', resolution_m=250, access_method='WCS_nearest_cell')
    return result


class EnvironmentService:
    def __init__(self, weather=fetch_weather, soil=fetch_soil, clock=time.monotonic,
                 key=None, pool=POOL, historical_weather=fetch_historical_weather):
        self.weather, self.soil, self.clock, self.key, self.pool = weather, soil, clock, key, pool
        self.historical_weather = historical_weather
        self.lock = Lock()
        self.cache = OrderedDict()
        self.budgets = {}

    def _allow(self, name, count, limit, window=60):
        now = self.clock()
        with self.lock:
            queue = self.budgets.setdefault(name, deque())
            while queue and queue[0] <= now - window:
                queue.popleft()
            if len(queue) + count > limit:
                return False
            queue.extend([now] * count)
            # Bound idle account entries, never evict an active rate window.
            if len(self.budgets) > 1024:
                self.budgets = {key: q for key, q in self.budgets.items() if q and (key == 'archive_day' or q[-1] > now - 60)}
            return True

    def _cached(self, key):
        with self.lock:
            entry = self.cache.get(key)
            if entry is None:
                return None
            expiry, value = entry
            if expiry <= self.clock():
                del self.cache[key]
                return None
            self.cache.move_to_end(key)
            result = deepcopy(value)
            result['cached'] = True
            return result

    def _store(self, key, value):
        if value['status'] == 'ok':
            ttl = 600 if value['kind'] == 'current' else 86400
        else:
            ttl = 300 if value['status'] == 'partial' else 30
        with self.lock:
            current = self.cache.get(key)
            if (current is not None and current[0] > self.clock()
                    and current[1]['status'] == 'ok' and value['status'] != 'ok'):
                # A parallel rate-limited request must not evict data obtained
                # by the already-running request for this exact owner/point.
                return
            self.cache[key] = (self.clock() + ttl, deepcopy(value))
            self.cache.move_to_end(key)
            while len(self.cache) > 256:
                self.cache.popitem(last=False)

    def lookup(self, owner, lat, lon, at=None, near_capture=False, soil_only=False):
        point({'lat': lat, 'lon': lon})
        historical = at is not None and not (
            near_capture and abs(datetime.now(timezone.utc) - at) <= WEATHER_CAPTURE_WINDOW
        )
        if not self._allow(('owner', owner), 1, 10):
            raise HTTPException(429, 'Too many environment requests; retry in one minute', headers={'Retry-After': '60'})
        result, jobs, cache_keys = {}, {}, {}
        for kind in (('soil',) if soil_only else ('weather', 'soil')):
            cache_key = (owner, kind, lat, lon)
            if kind == 'weather' and at is not None:
                cache_key += (at, historical)
            cache_keys[kind] = cache_key
            cached = self._cached(cache_key)
            if cached is not None:
                result[kind] = cached
                continue
            item = result[kind] = envelope(kind, lat, lon, at, historical)
            if kind == 'weather' and historical:
                # A 14-variable query can count as more than one free call.
                if not self._allow('archive', 1, 30) or not self._allow('archive_day', 1, 3000, 86400):
                    item['reason'] = 'provider_rate_limited'
                else:
                    jobs[kind] = self.pool.submit(self.historical_weather, lat, lon, at)
            elif kind == 'weather':
                if self.key is None:
                    from config import settings
                    api_key = settings.weather_api_key
                else:
                    api_key = self.key
                if not api_key:
                    item['reason'] = 'provider_not_configured'
                elif not self._allow('weather', 1, 30):
                    item['reason'] = 'provider_rate_limited'
                else:
                    jobs[kind] = self.pool.submit(self.weather, lat, lon, api_key)
            elif abs(lat) > 89.998 or abs(lon) > 179.998:
                item['reason'] = 'no_coverage'
            elif not self._allow('soil_wcs', 5, 5):
                item['reason'] = 'provider_rate_limited'
            else:
                jobs[kind] = {name: self.pool.submit(self.soil, lat, lon, name) for name in SOIL_FIELDS}
        deadline = time.monotonic() + 7
        for kind, future in jobs.items():
            item = result[kind]
            if kind == 'weather':
                try:
                    payload = future.result(timeout=max(0, deadline - time.monotonic()))
                    if historical:
                        item.update(payload)
                    else:
                        values, data_at = payload
                        if at is not None and abs(datetime.fromisoformat(data_at) - at) > WEATHER_CAPTURE_WINDOW:
                            raise ProviderFailure('weather_time_mismatch')
                        item.update(value=values, data_at=data_at, status='ok', reason=None)
                except FutureTimeout:
                    future.cancel()
                    item['reason'] = 'provider_timeout'
                except ProviderFailure as error:
                    item['reason'] = error.reason
            else:
                properties, errors = [], []
                for task in future.values():
                    try:
                        value = task.result(timeout=max(0, deadline - time.monotonic()))
                        if value is not None:
                            properties.append(value)
                    except FutureTimeout:
                        task.cancel()
                        errors.append('provider_timeout')
                    except ProviderFailure as error:
                        errors.append(error.reason)
                if properties:
                    item.update(value={'properties': properties}, status='partial' if errors or len(properties) < 5 else 'ok',
                                reason='partial_data' if errors or len(properties) < 5 else None)
                else:
                    item['reason'] = errors[0] if errors else 'no_coverage'
            item['retrieved_at'] = utc_now()
        for kind, item in result.items():
            if not item['cached']:
                self._store(cache_keys[kind], item)
        return {'environment_version': 1, **result}


SERVICE = EnvironmentService()


@router.get('')
def current_environment(response: Response, lat: float = Query(..., ge=-90, le=90),
                        lon: float = Query(..., ge=-180, le=180), owner=Depends(current_user),
                        at: datetime | None = Query(None), near_capture: bool = False,
                        soil_only: bool = False):
    # In-memory cache is owner scoped; proxies/browser caches must never reuse
    # an authenticated response across sessions.
    response.headers['Cache-Control'] = 'private, no-store'
    response.headers['Vary'] = 'Authorization'
    try:
        point({'lat': lat, 'lon': lon})
    except ValueError:
        raise HTTPException(422, 'Invalid WGS84 coordinates') from None
    if (at is None and near_capture) or (at is not None and soil_only):
        raise HTTPException(422, 'Invalid weather lookup mode')
    if at is None and not soil_only:
        return SERVICE.lookup(owner, lat, lon)
    if at is not None:
        if at.utcoffset() is None:
            raise HTTPException(422, 'Capture time requires a timezone')
        try:
            at = at.astimezone(timezone.utc)
        except (ValueError, OverflowError):
            raise HTTPException(422, 'Invalid capture time') from None
        now = datetime.now(timezone.utc)
        if at.year < 1979 or at > now + timedelta(minutes=5):
            raise HTTPException(422, 'Capture time is outside the weather archive')
    return SERVICE.lookup(owner, lat, lon, at=at, near_capture=near_capture, soil_only=soil_only)
