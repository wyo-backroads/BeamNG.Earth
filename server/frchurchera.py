"""Construction periods and explicitly tagged architectural styles of French churches."""

from datetime import date
from numbers import Real
import re
import unicodedata


RAW_DATE_KEYS = ('construction:date', 'construction_date', 'start_date')
DATE_KEYS = RAW_DATE_KEYS + ('_year', '_osm_year', '_bdtopo_year')
STYLE_KEYS = ('building:architecture', 'architecture', 'architectural_style', 'building:style')
MIN_YEAR, MAX_YEAR = 500, 2100
_UNKNOWN = {'', 'unknown', 'unspecified', 'unclassified', 'none', 'n/a', 'yes', 'no'}

_ISO = re.compile(r'([0-9]{3,4})(?:-([0-9]{2})(?:-([0-9]{2}))?)?')
_DECADE = re.compile(r'([0-9]{3,4})s')
_RANGE = re.compile(r'\s*(?:\.\.|\u2013|\u2014|/|\bto\b|\bà\b)\s*|(?<=[0-9])\s*-\s*(?=[0-9]{3,4}$)')
_BOUND = re.compile(r'(before\s+|after\s+|avant\s+|après\s+|<=|>=|<|>)\s*(.+)')
_APPROXIMATE = re.compile(r'^(?:[~≈]\s*|(?:ca\.?|c\.|circa|vers)\s+)')
_CENTURY = re.compile(
    r'(?:(early|mid|late|d[ée]but|milieu|fin)\s+(?:du\s+)?)?'
    r'(?:c\s*([0-9]{1,2})|([0-9]{1,2}|[ivx]{1,5})(?:th|st|nd|rd|er|e|ème)?\s+(?:century|siècle|c\.?))'
)
_ROMAN = 'i ii iii iv v vi vii viii ix x xi xii xiii xiv xv xvi xvii xviii xix xx xxi'.split()

_ARCHITECTURE = {
    'romanesque': ('romanesque', 'roman', 'style roman', 'norman', 'pre romanesque', 'préroman',
                   'roman lombard', 'neo romanesque', 'neo roman', 'néoroman', 'roman revival', 'romanesque revival'),
    'gothic': ('gothic', 'gothique', 'early gothic', 'high gothic', 'late gothic', 'gothique primitif',
               'rayonnant', 'rayonnant gothic', 'gothique rayonnant', 'flamboyant', 'flamboyant gothic',
               'gothique flamboyant', 'gothique méridional', 'gothic revival', 'neo gothic', 'neogothic',
               'neo gothique', 'néogothique'),
    'renaissance': ('renaissance', 'french renaissance', 'renaissance française', 'mannerism', 'maniérisme'),
    'baroque': ('baroque', 'french baroque', 'baroque français', 'rococo', 'neo baroque', 'néobaroque'),
    'neoclassical': ('neoclassical', 'neo classical', 'néoclassique', 'neo classique', 'classical', 'classique',
                     'classical revival', 'palladian', 'palladianism'),
    'revival': ('eclectic', 'eclecticism', 'éclectique', 'historicism', 'historicisme', 'beaux arts'),
    'modern': ('modern', 'moderne', 'modernism', 'modernisme', 'contemporary', 'contemporain',
               'brutalism', 'brutalisme', 'art deco', 'art nouveau'),
}
_END_YEARS = ((1150, 'romanesque'), (1500, 'gothic'), (1620, 'renaissance'), (1760, 'baroque'),
              (1830, 'neoclassical'), (1950, 'revival'))


def _normalize(value):
    value = unicodedata.normalize('NFKD', value.casefold())
    return ' '.join(re.findall(r'[a-z0-9]+', ''.join(c for c in value if not unicodedata.combining(c))))


_STYLE_BY_NAME = {_normalize(name): era for era, names in _ARCHITECTURE.items() for name in names}


def _bounded(first, last):
    return (first, last) if MIN_YEAR <= first <= last <= MAX_YEAR else None


def _precise_period(text):
    if match := _ISO.fullmatch(text):
        y, m, d = match.groups()
        year = int(y)
        try:
            date(year, int(m or 1), int(d or 1))
        except ValueError:
            return None
        return _bounded(year, year)
    if match := _DECADE.fullmatch(text):
        year = int(match.group(1))
        return _bounded(year, year + 9) if year % 10 == 0 else None
    if match := _CENTURY.fullmatch(text):
        part, code, ordinal = match.groups()
        number = code or ordinal
        if number.isdecimal():
            century = int(number)
        elif number in _ROMAN:
            century = _ROMAN.index(number) + 1
        else:
            return None
        first = (century - 1) * 100 + 1
        lo, hi = {'early': (0, 32), 'début': (0, 32), 'debut': (0, 32),
                  'mid': (33, 65), 'milieu': (33, 65), 'late': (66, 99), 'fin': (66, 99)}.get(part, (0, 99))
        return _bounded(first + lo, first + hi)
    return None


def _period(value):
    if isinstance(value, Real) and not isinstance(value, bool):
        if MIN_YEAR <= value <= MAX_YEAR and int(value) == value:
            return int(value), int(value)
        return None
    if not isinstance(value, str) or len(value) > 120:
        return None
    value = ' '.join(value.strip().casefold().split())
    if match := _BOUND.fullmatch(value):
        op, text = match.groups()
        inner = _precise_period(text)
        if inner is None:
            return None
        first, last = inner
        if op.startswith(('before', 'avant', '<')):
            return _bounded(MIN_YEAR, last if op == '<=' else first - 1)
        return _bounded(first if op == '>=' else last + 1, MAX_YEAR)
    approx = value.endswith('?') or _APPROXIMATE.match(value) is not None
    precise = _APPROXIMATE.sub('', value).rstrip('?').rstrip()
    if result := _precise_period(precise):
        first, last = result
        return _bounded(first - 10, last + 10) if approx else result
    ends = _RANGE.split(precise)
    if len(ends) == 2 and not approx:
        first, last = (_precise_period(s) for s in ends)
        if first is not None and last is not None and first[0] <= last[0]:
            return _bounded(first[0], last[1])
    return None


def construction_period(attrs):
    """Bounds of the mapped construction date. Prefer an explicit raw tag to a normalized year."""
    for key in DATE_KEYS:
        value = attrs.get(key)
        if isinstance(value, str) and value.strip().casefold() in _UNKNOWN:
            continue
        period = _period(value)
        if period is not None or (isinstance(value, str) and key in RAW_DATE_KEYS):
            return period
    return None


def _dated_era(year):
    if year >= 950:
        return next((era for end, era in _END_YEARS if year < end), None)
    return None


def era_from(attrs):
    """Prefer a recognized explicit architecture tag, or infer one era from a consistent date range."""
    for key in STYLE_KEYS:
        value = attrs.get(key)
        if not isinstance(value, str) or value.strip().casefold() in _UNKNOWN:
            continue
        if len(value) > 120:
            return None
        styles = {_STYLE_BY_NAME.get(_normalize(s)) for s in value.split(';')}
        return styles.pop() if len(styles) == 1 else None
    if period := construction_period(attrs):
        first, last = map(_dated_era, period)
        if first == last:
            return first
    return None
