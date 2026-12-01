"""French destination legends and conservative green-pole classification.

The official 2025 inventory is a fallback. Explicit mapped and reviewed
colour registers take precedence over name-based classification.
"""
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

DATA = Path(__file__).with_name('data')/'fr_green_poles_2025.json'


def key(value):
    text = unicodedata.normalize('NFKC', str(value)).upper()
    text = unicodedata.normalize('NFKD', text).replace('Œ', 'OE').replace('Æ', 'AE')
    text = ''.join(c for c in text if not unicodedata.combining(c))
    text = ' '.join(re.findall(r'[A-Z0-9]+', text))
    text = re.sub(r'\bST\b', 'SAINT', text)
    return re.sub(r'\bSTE\b', 'SAINTE', text)


@lru_cache(maxsize=1)
def green_poles():
    doc = json.loads(DATA.read_text(encoding='utf-8'))
    if doc['format'] != 1:
        raise ValueError('Unsupported French green-pole inventory')
    names = set()
    for row in doc['rows']:
        names.add(key(row['name']))
        names.update(key(n) for n in row['name'].split('|'))
    return names


ALIASES = {
    'CLERMONT FD': 'CLERMONT FERRAND',
    'CLERMONT F D': 'CLERMONT FERRAND',
}

TOURIST_COLOURS = frozenset({'brown', 'brun', 'marron', '#964b00', '#663300', '#8b4513', '#a52a2a'})
TOURIST_SYMBOLS = {
    'CASTLE': 'castle', 'CHATEAU': 'castle', 'HISTORIC CASTLE': 'castle', 'CASTLE RUINS': 'castle',
    'RUINED CASTLE': 'castle', 'MUSEUM': 'museum', 'MUSEE': 'museum', 'TOURISM MUSEUM': 'museum',
    'FR MUSEUM OF FRANCE': 'museum',
    'MONUMENT': 'monument', 'HISTORIC': 'monument', 'HISTORIC MONUMENT': 'monument', 'MONUMENT HISTORIQUE': 'monument',
    'CATHEDRAL': 'monument', 'CATHEDRALE': 'monument', 'ABBEY': 'monument', 'ABBAYE': 'monument',
    'VINEYARD': 'vineyard', 'VIGNOBLE': 'vineyard', 'LANDUSE VINEYARD': 'vineyard',
    'TOURISM': 'tourism', 'TOURISME': 'tourism', 'ATTRACTION': 'tourism', 'TOURISM ATTRACTION': 'tourism',
    'FR RANKED SITE': 'tourism', 'UNESCO': 'tourism', 'WORLD HERITAGE': 'tourism', 'WORLD HERITAGE SITE': 'tourism',
    'CONSERVATION AREA': 'tourism', 'FR PROTECTED COAST': 'tourism', 'FR BRIERE REGIONAL PARK': 'tourism',
    'FR GASCONY HEATHLAND REGIONAL PARK': 'tourism', 'FR NORTHERN VOSGES REGIONAL PARK': 'tourism',
    'NATIONAL PARK': 'tourism', 'NATURAL PARK': 'tourism', 'PROTECTED PARK': 'tourism',
}
REVIEWED_TOURISM = {
    'CHATEAU DE CHAMBORD': 'castle', 'VESTIGES DU CHATEAU': 'castle', 'MUSEE DU LOUVRE': 'museum',
    'LA CITE DU VIN': 'museum', 'CITE DU VIN': 'museum', 'FORT DE DOUAUMONT': 'monument',
    'TOUR EIFFEL': 'monument', 'ARC DE TRIOMPHE': 'monument', 'PONT DU GARD': 'monument',
    'ROUTE DES VINS D ALSACE': 'vineyard',
}
CASTLE_TOWNS = frozenset({
    'CHATEAU THIERRY', 'CHATEAU RENAULT', 'CHATEAU DU LOIR', 'LE CHATEAU D OLERON', 'CHATEAU D OLERON',
    'LE CHATEAU D OLONNE', 'CHATEAU D OLONNE', 'CHATEAU D OEX',
})
STREET_OR_DISTRICT = re.compile(
    r'^(?:RUE|AVENUE|BOULEVARD|ROUTE|CHEMIN|IMPASSE|QUAI|ALLEE|PLACE|SQUARE|PASSAGE|'
    r'PROMENADE|PARKING|LOTISSEMENT|QUARTIER|ZONE|CENTRE VILLE)\b'
)
TOURIST_LEGENDS = (
    (re.compile(r'^(?:(?:VESTIGES|RUINES) (?:DE|DU|DES) |LE )?CHATEAU (?:DE|DU|DES|D) .+'), 'castle'),
    (re.compile(r'^MUSEE(?: |$)'), 'museum'),
    (re.compile(r'^(?:CATHEDRALE(?: |$)|(?:ABBAYE|CITADELLE|MEMORIAL) (?:DE|DU|DES|D|SAINT|SAINTE|NOTRE) .+|'
                r'MONUMENT (?:HISTORIQUE|NATIONAL|AUX MORTS)(?: |$)|SITE ARCHEOLOGIQUE(?: |$))'), 'monument'),
    (re.compile(r'^VIGNOBLES? (?:DE|DU|DES|D) .+'), 'vineyard'),
)


def is_green(value):
    name = key(value)
    return ALIASES.get(name, name) in green_poles()


@lru_cache(maxsize=4096)
def _tourist_legend(value):
    name = key(value)
    if name in REVIEWED_TOURISM:
        return REVIEWED_TOURISM[name]
    if (name in CASTLE_TOWNS or STREET_OR_DISTRICT.match(name)
            or name.endswith((' CENTRE', ' CENTRE VILLE', ' AUTRES QUARTIERS'))):
        return None
    return next((kind for rule, kind in TOURIST_LEGENDS if rule.match(name)), None)


def tourist_kind(value, *, colour=None, symbol=None):
    """Identify a tourist legend from a typed symbol, brown paint or a distinctive signed landmark."""
    value = str(value or '')
    if not value.strip():
        return None
    mapped = key(symbol) if symbol else ''
    if mapped in ('AIRPORT', 'AEROPORT', 'AERODROME', 'FERRY', 'MOTORWAY', 'AUTOROUTE'):
        return None
    kind = TOURIST_SYMBOLS.get(mapped)
    if kind is None or kind == 'tourism' or mapped == 'HISTORIC':
        kind = _tourist_legend(value) or kind
    if kind is None and str(colour or '').strip().casefold() in TOURIST_COLOURS and not pictogram(value):
        return 'tourism'
    return kind


def pictogram(value, mapped=None):
    """Use an explicit symbol or a destination that clearly names the facility."""
    mapped = str(mapped or '').strip().casefold()
    if mapped:
        return {'airport': 'airport', 'aerodrome': 'airport', 'ferry': 'ferry',
                'motorway': 'motorway', 'autoroute': 'motorway'}.get(mapped, '')
    name = key(value)
    if re.fullmatch(r'(?:(?:AUTOROUTE|VERS) )?A ?[0-9]{1,4}[A-Z]?', name) or name in ('AUTOROUTE', 'AUTOROUTES'):
        return 'motorway'
    if re.match(r'^(?:RUE|AVENUE|BOULEVARD|ROUTE|CHEMIN|IMPASSE|QUAI|ALLEE|PARKING)\b', name):
        return ''
    if re.search(r'\b(?:AEROPORTS?|AEROGARE|AERODROME|AIRPORT|EUROAIRPORT)\b', name):
        return 'airport'
    if re.search(r'\b(?:CAR FERRY|FERRIES|FERRY)\b', name) or re.match(r'^BAC(?: DE\b|$)', name):
        return 'ferry'
    return ''


def legend_chars(value):
    """Expand typographic superscripts into existing normal glyphs and scales.

    For example Fᵈ uses the ordinary D in a raised, smaller quad: it never asks
    the shared atlas for a missing modifier-letter glyph or changes its UVs.
    """
    out = []
    for char in unicodedata.normalize('NFC', str(value)):
        super_letter = unicodedata.decomposition(char).startswith('<super>')
        chars = unicodedata.normalize('NFKC', char).upper() if super_letter else char
        for c in chars:
            out.append((c, .60 if super_letter else 1.))
    return out
