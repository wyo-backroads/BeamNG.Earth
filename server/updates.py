"""Scenery version parsing and allowlisted browser links. No official application feed."""
import os
import re
import sys

REPO = "TecnaGamer/BeamNG.Earth"
PAGE_URL = f"https://github.com/{REPO}/releases"      # the downloads (.exe / AppImage)
# the folder with VERSION: above server/, or the packaged app's bundle (launcher.py frozen by PyInstaller, where
# every module sits at the bundle's top)
ROOT = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def local_version(root=ROOT):
    """This copy's VERSION (the folder above server/), or None."""
    try:
        with open(os.path.join(root, "VERSION"), encoding="utf-8") as f:
            v = f.read().strip()
        return v or None
    except OSError:
        return None


def parse(v):
    """(major, minor, patch, release) of a version like "1.4.0-preview" ("-..." is a pre-release: below the same
    numbers without it; its dot-separated parts compared one by one, numbers as numbers, as semver: "beta" <
    "beta.dev.9" < "beta.dev.10"); None when it is not one."""
    m = re.fullmatch(r"\s*v?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:-([0-9A-Za-z.-]+))?\s*", str(v or ""))
    if not m:
        return None
    nums = tuple(int(g or 0) for g in m.groups()[:3])
    if not m.group(4):
        return nums + ((1, ()),)
    ids = tuple((0, int(x), "") if x.isdigit() else (1, 0, x) for x in m.group(4).split("."))
    return nums + ((0, ids),)


def is_dev(v):
    """Is version v a development build (a pre-release of the dev branch: "...dev.<n>")?"""
    p = parse(v)
    return p is not None and any(i[2] == "dev" for i in p[3][1])


def newer(latest, current):
    """Is version latest newer than current? (False when either is not a version.)"""
    a, b = parse(latest), parse(current)
    return a is not None and b is not None and a > b


def check(current, net=None):
    """Scenery does not consult the official application feed."""
    return None


def releases(net, fresh=False):
    return []


def newest_release(net, fresh=False):
    return None


OPEN_PREFIX = f"https://github.com/{REPO}/"
OPEN_EXACT = ("https://discord.gg/tgf", "https://ko-fi.com/tecnagamer", "https://www.patreon.com/tecnagamer", f"https://github.com/{REPO}")
_PROFILE = re.compile(r"https://github\.com/[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")


def openable(url):
    """Whether open_page may open url: this project's GitHub pages, OPEN_EXACT, or a GitHub user's profile."""
    if not isinstance(url, str) or any(c in url for c in ' "\'<>`\\\n\r'):
        return False
    return url.startswith(OPEN_PREFIX) or url in OPEN_EXACT or _PROFILE.fullmatch(url) is not None


def open_page(url, popen=None, allow=None):
    """Open url (openable: this project's pages and the About page's links; or allow(url): the Add-ons page's links,
    addons.Addons.openable) in the player's browser, without waiting.
    Returns True if a browser was asked. On Linux xdg-open runs with the packaged app's library and Python paths taken out of its
    environment (the AppImage's own libraries broke the browser it starts)."""
    import subprocess
    # (allow: https, or a companion add-on's own page on this computer: http://127.0.0.1 / localhost, addons.py)
    local = isinstance(url, str) and url.startswith(("http://127.0.0.1:", "http://localhost:"))
    if not openable(url) and not (allow is not None and isinstance(url, str) and (url.startswith("https://") or local)
                                  and not any(c in url for c in ' "\'<>`\\\n\r') and allow(url)):
        return False
    popen = popen or subprocess.Popen
    try:
        if sys.platform == "win32":
            os.startfile(url)       # noqa: S606 (the default browser)
            return True
        env = {k: v for k, v in os.environ.items()
               if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH", "APPDIR", "APPIMAGE", "ARGV0")}
        cmd = ["open", url] if sys.platform == "darwin" else ["xdg-open", url]
        popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return True
    except (OSError, ValueError):
        return False
