"""Ordinary French road references, including alphanumeric and BIS/TER suffixes."""

import re


PREFIXES = 'ACDENMST'
NUMBER = r'[0-9]{1,4}(?:\s*(?:BIS|TER)|[A-Z])?'
_ROUTE = re.compile(rf'([{PREFIXES}])\s*({NUMBER})')
_SEPARATORS = re.compile(r'[;,/|–—-]')
_ITEM = rf'[{PREFIXES}]\s*[0-9]{{1,4}}(?:\s*(?:BIS|TER)|[A-Z](?!\s*\d))?'
_SPACED_LIST = re.compile(rf'{_ITEM}(?:\s+{_ITEM})+')
_FIND_ITEM = re.compile(_ITEM)


def parse(value, prefixes=PREFIXES):
    """Return (prefix, number with suffix) for one complete reference."""
    match = _ROUTE.fullmatch(''.join(str(value or '').upper().split()))
    if match is None or match[1] not in prefixes:
        return None
    if match[1] == 'S' and not re.fullmatch(r'[0-9]{1,3}', match[2]):
        return None
    return match[1], match[2]


def normalize(value, prefixes=PREFIXES):
    """Return the compact form used on guide cartouches, preserving leading zeros."""
    route = parse(value, prefixes)
    return ''.join(route) if route else ''


def find(value, *, strict=False):
    """Read complete references in a route list, with stable order and no duplicates."""
    values = value if isinstance(value, (list, tuple)) else (value,)
    found = {}
    for item in values:
        for part in _SEPARATORS.split(str(item or '').upper().strip().strip('[]')):
            part = part.strip()
            if route := parse(part):
                found[route] = None
            elif _SPACED_LIST.fullmatch(part):
                routes = [parse(match[0]) for match in _FIND_ITEM.finditer(part)]
                if strict and None in routes:
                    return ()
                found.update((route, None) for route in routes if route is not None)
            elif strict and part:
                return ()
    return tuple(found)


def labels(value, *, strict=False):
    return tuple(' '.join(route) for route in find(value, strict=strict))


def compact(value):
    return tuple(''.join(route) for route in find(value))
