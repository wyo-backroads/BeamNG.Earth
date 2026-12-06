"""Ordinary French road references, including alphanumeric and BIS/TER suffixes."""

import re


PREFIXES = 'ACDENMT'
NUMBER = r'[0-9]{1,4}(?:\s*(?:BIS|TER)|[A-Z])?'
_ROUTE = re.compile(rf'([{PREFIXES}])\s*({NUMBER})')
_SEPARATORS = re.compile(r'[;,/|–-]')


def parse(value, prefixes=PREFIXES):
    """Return (prefix, number with suffix) for one complete reference."""
    match = _ROUTE.fullmatch(''.join(str(value or '').upper().split()))
    if match is None or match[1] not in prefixes:
        return None
    return match[1], match[2]


def normalize(value, prefixes=PREFIXES):
    """Return the compact form used on guide cartouches, preserving leading zeros."""
    route = parse(value, prefixes)
    return ''.join(route) if route else ''


def find(value):
    """Read complete references in a route list, with stable order and no duplicates."""
    return tuple(dict.fromkeys(route for item in _SEPARATORS.split(str(value or '')) if (route := parse(item))))
