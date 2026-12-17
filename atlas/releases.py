"""Published notes are text only. The executable trust root is the bundled manifest."""
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

BASE = Path(__file__).resolve().parent
BUILD = json.loads((BASE / 'manifest.json').read_text('utf8'))
REPOS = dict(scenery='wyo-backroads/BeamNG.Earth', original='TecnaGamer/BeamNG.Earth')
LEGACY = {}  # No legacy Scenery release proved to be an authorized player release.
TAGS = dict(scenery=r'scenery-v\d+\.\d+\.\d+', original=r'v\d+\.\d+\.\d+-beta')
FILE = 'BeamNG.Earth-' + BUILD['original'][1:] + '.exe'
SOURCE = 'https://github.com/' + REPOS['original'] + '/releases/download/' + BUILD['original'] + '/' + FILE


def read(path, default=None):
    try:
        return json.loads(path.read_text('utf8'))
    except (ValueError, OSError):
        return default


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.writing')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def clean(text):
    if "### Added" in text:
        text = text[text.index("### Added"):]
    text = re.sub(r"(?m)^\|.*$", "", text)
    text = re.sub(r'(?s)<!--.*?-->|<[^>]*>|!\[[^]]*\]\([^)]*\)', '', text)
    text = re.sub(r'\[([^]]*)\]\([^)]*\)', r'\1', text)
    text = re.split(r'(?im)^\s*(?:[-—–]{2,}|#{0,6}\s*(?:contributors|credits|thanks to|authors?|signed|cheers|regards)\b|[—–]\s*\S)', text)[0]
    text = re.sub(r'(?i)https?://\S+|@\S+|wyo-backroads|[\x00-\x09\x0b-\x1f\u202a-\u202e]|[*#\x60]', '', text)
    return '\n'.join(l.strip() for l in text.splitlines() if l.strip())[:9000]


def published(edition, rows):
    result = []
    for r in rows:
        if not isinstance(r, dict) or r.get('draft') or not r.get('published_at'):
            continue
        tag = str(r.get('tag_name'))
        if not re.fullmatch(TAGS[edition], tag) and not (edition == 'scenery' and tag in LEGACY):
            continue
        if edition == 'scenery' and r.get('prerelease'):
            continue
        result.append(dict(tag=tag, title=clean(r.get('name') or tag)[:135] or tag,
                           body=clean(r.get('body') or ''), date=r['published_at'][:10],
                           url='https://github.com/' + REPOS[edition] + '/releases/tag/' + tag))
    return sorted(result, key=lambda x: x['date'], reverse=True)[:12]


class VerifiedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urlsplit(newurl)
        if u.scheme != 'https' or u.netloc not in ('release-assets.githubusercontent.com',
                                                   'objects.githubusercontent.com', 'github-releases.githubusercontent.com'):
            raise ValueError('Unexpected download host. No file installed.')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def refresh(folder, edition):
    path = folder / 'news.json'
    old = read(path, {})
    if time.time() < old.get('retry', 0):
        return old
    result = dict(old)
    headers = {'User-Agent': 'Atlas-community/' + BUILD['atlas'], 'Accept': 'application/vnd.github+json'}
    if old.get('etag'):
        headers['If-None-Match'] = old['etag']
    url = 'https://api.github.com/repos/' + REPOS[edition] + '/releases?per_page=100'
    try:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.build_opener(VerifiedRedirect()).open(request, timeout=9) as resp:
            if resp.geturl() != url:
                raise ValueError()
            rows = json.loads(resp.read(4 << 20))
            if not isinstance(rows, list):
                raise ValueError()
            result = dict(items=published(edition, rows), etag=resp.headers.get('ETag'))
    except urllib.error.HTTPError as e:
        if e.code == 304:
            result["offline"] = False
        if e.code != 304:
            result.update(offline=True, retry=time.time() + (3600 if e.code in (429, 403) else 300))
    except (OSError, ValueError, TypeError, AttributeError):
        result.update(offline=True, retry=time.time()+180)
    if not result.get('offline'):
        result.update(offline=False, updated=int(time.time()), retry=time.time()+900)
    save(path, result)
    return result


def trusted(file):
    if not file.is_file() or file.stat().st_size != BUILD['originalSize']:
        return False
    with file.open('rb') as f:
        valid = f.read(2) == b'MZ'
        f.seek(0)
        return valid and hashlib.file_digest(f, 'sha256').hexdigest() == BUILD['originalSha256']


def check_signature(file):
    exe = Path(os.environ['SystemRoot']) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
    code = '(Get-AuthenticodeSignature -LiteralPath $env:ATLAS_CHECK).Status.ToString()'
    r = subprocess.run([str(exe), '-NoProfile', '-NonInteractive', '-Command', code], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW, timeout=35, env=dict(os.environ, ATLAS_CHECK=str(file)))
    if r.returncode or r.stdout.strip() not in (b'Valid', b'NotSigned'):
        raise ValueError('Windows could not verify the release signature. No launch.')


def acquire(target, stop, progress, existing=None):
    if trusted(target):
        check_signature(target)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name('pending.exe')
    try:
        src = existing.open('rb') if existing else urllib.request.build_opener(VerifiedRedirect()).open(SOURCE, timeout=20)
        with src, part.open('wb') as out:
            while block := src.read(1024 * 1024):
                if stop.is_set() or out.tell() + len(block) > BUILD['originalSize']:
                    raise ValueError('Download cancelled or invalid size.')
                out.write(block)
                progress('Verifying local copy' if existing else 'Downloading original • %d%%' % (out.tell()*100/BUILD['originalSize']))
            out.flush()
            os.fsync(out.fileno())
        if not trusted(part):
            raise ValueError('Incomplete or untrusted release. Retry from a trusted connection.')
        check_signature(part)
        if not stop.is_set():
            part.replace(target)
    finally:
        part.unlink(missing_ok=True)
