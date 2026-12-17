"""Private loopback UI. No local filesystem routes, cross-origin calls or freeform command inputs."""
import ctypes
import hmac
import json
import mimetypes
import os
import secrets
import subprocess
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from . import intent, releases
from .session import Session
from .releases import read, save, BASE, BUILD


class App:
    def __init__(self, home):
        self.session = s = Session(home)
        self.key = secrets.token_urlsafe(32)
        self.last = time.monotonic()
        self.places = list(intent.cards().values())
        rotation = home/'rotation.json'
        self.index = int(read(rotation, 0)) % len(self.places)
        save(rotation, self.index+1)
        self.feeds = {}
        for edition, folder in [('scenery',s.sc), ('original',s.original)]:
            self.feeds[edition] = read(folder/'news.json', {})

    def refresh(self, name, path):
        self.feeds[name] = releases.refresh(path, name)

    def state(self, init=False):
        self.last = time.monotonic()
        s = self.session
        result = dict(status=s.status, prefs=s.prefs, runtime=s.runtime, busy=s.busy, cancel=s.cancellable,
                      recovery=not s.busy and s.act.journal.exists(), installed=s.installed, local=bool(s.local),
                      failure=s.failure, feeds=self.feeds)
        if init:
            result.update(build=BUILD, cards=self.places, index=self.index, dest='%LOCALAPPDATA%'+chr(92)+'Atlas'+chr(92)+str(s.target.parent.relative_to(s.home)).replace('/',chr(92)))
        return result

    def post(self, data):
        action = data['action']
        if action not in ('state','init'):
            if action in ('folder','share','logs'):
                if action == 'share':
                    self.session.share()
                os.startfile(str(self.session.sc if action=='logs' else self.session.diagnostics))
            else:
                self.session.enqueue(action, data)
        return self.state(action=='init')


class UI(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, data, mime='application/json', code=200):
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'")
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        name = 'index.html' if self.path=='/' else self.path[1:]
        if self.headers.get('Host') != self.server.authority or name not in self.server.assets:
            return self.send(b'',code=404)
        mime = {'.css':'text/css','.js':'text/javascript','.html':'text/html','.svg':'image/svg+xml'}[Path(name).suffix]
        self.send((BASE/'ui'/name).read_bytes(), mime+'; charset=utf-8')

    def do_POST(self):
        app = self.server.app
        if (self.path != '/api' or self.headers.get('Host') != self.server.authority
                or self.headers.get('Origin') != 'http://'+self.server.authority
                or not hmac.compare_digest(self.headers.get('X-Atlas',''),app.key)):
            return self.send(b'',code=403)
        try:
            n = int(self.headers['Content-Length'])
            if not 0 < n < 1024:
                raise ValueError('Invalid operation')
            data = app.post(json.loads(self.rfile.read(n)))
        except (ValueError, OSError, TypeError, KeyError) as e:
            data = {'error':str(e) if isinstance(e,ValueError) else 'Action unavailable. Reopen Atlas.'}
        self.send(json.dumps(data).encode())


def serve(home):
    http = ThreadingHTTPServer(('127.0.0.1',0),UI)
    http.authority = '127.0.0.1:%d' % http.server_port
    http.assets = {p.name for p in (BASE/'ui').iterdir() if p.suffix in ('.css','.html','.js','.svg')}
    http.app = App(home)
    url = 'http://'+http.authority+'/#'+http.app.key
    threading.Thread(target=http.serve_forever,daemon=True).start()
    return http,url


def show(home, url):
    for k in ('ProgramFiles(x86)','ProgramFiles','LOCALAPPDATA'):
        edge = Path(os.environ.get(k,''))/'Microsoft/Edge/Application/msedge.exe'
        if edge.is_absolute() and edge.is_file():
            try:
                subprocess.Popen([str(edge),'--app='+url,'--user-data-dir='+str(home/'Window'),
                                  '--no-first-run','--no-default-browser-check','--window-size=1060,1020'])
                return
            except OSError:
                pass
    webbrowser.open(url)


def run(home):
    import msvcrt
    path = home/'instance.json'
    with (home/'atlas.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            import re
            current = read(path, '')
            if re.fullmatch(r'http://127\.0\.0\.1:\d+/#[-\w]+',current):
                show(home,current)
            return
        http,url = serve(home)
        save(path,url)
        app = http.app
        s = app.session
        if s.act.journal.exists():
            s.enqueue('recover',{})
        else:
            (s.sc/'drive.json').unlink(missing_ok=True)
        threading.Thread(target=s.locate,daemon=True).start()
        for key,folder in [('original',s.original),('scenery',s.sc)]:
            threading.Thread(target=app.refresh,args=(key,folder),daemon=True).start()
        show(home,url)
        while time.monotonic()-app.last<150 or s.busy:
            time.sleep(2)
        http.shutdown()
        path.unlink(missing_ok=True)
