"""Loopback-only keyboard/touch drive console for the tractor simulation."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import threading
import time
from urllib.parse import urlsplit

PAGE = """<!doctype html><html lang="en"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Boom tractor · MuJoCo</title><style>
*{box-sizing:border-box}body{margin:0 auto;padding:14px;max-width:1000px;background:#16201a;color:#f1f3e9;font:16px/1.4 system-ui,sans-serif}h1{font-size:24px;margin:0 0 8px}img{width:100%;display:block;min-height:120px;background:#233026}p{margin:8px 0}button{touch-action:none;user-select:none;background:#e2e8da;color:#132818;border:0;border-radius:5px;padding:14px;font-weight:600;font-size:16px}button:active,button.on{background:#a2c27b}.pad{display:grid;grid-template-columns:repeat(3,minmax(70px,1fr));gap:6px;max-width:520px}.pad button:first-child,.pad button:last-child{grid-column:2}.pad button:nth-child(2){grid-column:1}#state{font-variant-numeric:tabular-nums;color:#d2dec9}small{color:#d2dec9}</style>
<h1>Mechanical weeding · Tractor drive</h1><img id="frame" alt="Waiting for the live MuJoCo camera"><p id="state">Connecting…</p>
<div class="pad"><button data-k="w">Forward ↑</button><button data-k="a">Left ↶</button><button data-k="x">Stop</button><button data-k="d">Right ↷</button><button data-k="s">Reverse ↓</button></div>
<p><small>Hold W/A/S/D, the arrow keys, or the buttons. Release to stop. Space stops all motion. The payload controllers run automatically.</small></p>
<script>
const keys=new Set(), aliases={ArrowUp:'w',ArrowDown:'s',ArrowLeft:'a',ArrowRight:'d',' ':'x'};
let active=false, sending=false;
function stop(){keys.clear();active=true;document.querySelectorAll('button').forEach(b=>b.classList.remove('on'));send();}
function change(k,down){if(!'wasdx'.includes(k)||k.length!==1)return;active=true;if(k==='x'){stop();return}
if(down)keys.add(k);else keys.delete(k);document.querySelectorAll('button').forEach(b=>b.classList.toggle('on',keys.has(b.dataset.k)));send();}
function key(e,d){const k=aliases[e.key]||e.key.toLowerCase();if(['w','a','s','d','x'].includes(k)){e.preventDefault();change(k,d)}}
window.onkeydown=e=>key(e,true);window.onkeyup=e=>key(e,false);
for(const b of document.querySelectorAll('button')){b.onpointerdown=e=>{b.setPointerCapture(e.pointerId);change(b.dataset.k,true)};b.onpointerup=b.onpointercancel=b.onlostpointercapture=()=>change(b.dataset.k,false)}
window.onblur=()=>{if(active)stop()};document.onvisibilitychange=()=>{if(active&&document.hidden)stop()};
async function send(){if(!active||sending)return;sending=true;try{await fetch('/drive',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({speed:(keys.has('w') ? 0.20 : 0)-(keys.has('s') ? 0.15 : 0),yaw:(keys.has('a') ? 0.20 : 0)-(keys.has('d') ? 0.20 : 0)})})}catch{}finally{sending=false}}
setInterval(send,140);
async function view(){try{const r=await fetch('/state',{cache:'no-store'});const s=await r.json();document.querySelector('#state').textContent=s.ready?'Sim '+s.t.toFixed(1)+' s · '+s.actual.toFixed(2)+' m/s'+(s.counts||'')+' · '+(s.mode||'Eight arms · simulated detections'):'Press a drive control to begin';if(s.ready){const f=await fetch('/frame.jpg',{cache:'no-store'});if(f.ok){const im=document.querySelector('#frame'), old=im.src;im.src=URL.createObjectURL(await f.blob());if(old.startsWith('blob:'))URL.revokeObjectURL(old)}}}catch{document.querySelector('#state').textContent='Simulation offline'}setTimeout(view,180)}view();
</script></html>"""


class BoomDriveServer:
    def __init__(self, port):
        self._lock = threading.Lock()
        self._started = threading.Event()
        self._cmd = (0.0, 0.0)
        self._expiry = 0.0
        self._jpeg = b""
        self._state = {"ready": False}
        self._renderer = None
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, data=b"", kind="text/plain"):
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                route = urlsplit(self.path).path
                if route == "/":
                    return self.reply(200, PAGE.encode(), "text/html; charset=utf-8")
                with owner._lock:
                    state = owner._state
                    frame = owner._jpeg
                if route == "/state":
                    return self.reply(
                        200, json.dumps(state).encode(), "application/json"
                    )
                if route == "/frame.jpg":
                    return self.reply(200 if frame else 204, frame, "image/jpeg")
                self.reply(404)

            def do_POST(self):
                if self.path != "/drive":
                    return self.reply(404)
                host = self.headers.get("Host", "")
                origin = self.headers.get("Origin")
                if host.partition(":")[0] not in ("127.0.0.1", "localhost") or (
                    origin and urlsplit(origin).netloc != host
                ):
                    return self.reply(403)
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    if (
                        not 0 < n < 256
                        or self.headers.get_content_type() != "application/json"
                    ):
                        raise ValueError()
                    msg = json.loads(self.rfile.read(n))
                    speed, yaw = float(msg["speed"]), float(msg["yaw"])
                    if not (-0.15 <= speed <= 0.20 and abs(yaw) <= 0.20):
                        raise ValueError()
                except (KeyError, ValueError, TypeError):
                    return self.reply(400)
                with owner._lock:
                    owner._cmd = (speed, yaw)
                    owner._expiry = time.monotonic() + 0.55
                owner._started.set()
                self.reply(204)

        self.http = ThreadingHTTPServer(("127.0.0.1", port), Handler)

    def __enter__(self):
        self._thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self._thread.start()
        print(f"Tractor drive at http://127.0.0.1:{self.http.server_port}", flush=True)
        return self

    def __exit__(self, *exc):
        self.http.shutdown()
        self.http.server_close()
        self._thread.join()
        if self._renderer:
            self._renderer.close()

    def wait_for_operator(self):
        self._started.wait()

    def command(self, t):
        with self._lock:
            return self._cmd if time.monotonic() < self._expiry else (0.0, 0.0)

    def view(self, model, data, profile, status):
        import mujoco as mj
        from PIL import Image
        import numpy as np

        if self._renderer is None:
            self._renderer = mj.Renderer(model, 360, 640)
            self._opt = mj.MjvOption()
            self._opt.geomgroup[3:] = 0
            self._cam = mj.MjvCamera()
        chassis = model.body("element/chassis").id
        rot = data.xmat[chassis].reshape(3, 3)
        heading = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
        self._cam.lookat[:] = data.xpos[chassis] - 1.8 * rot[:, 0] + [0, 0, 0.45]
        self._cam.distance = 13.0
        self._cam.azimuth = heading + 20.0
        self._cam.elevation = -28.0
        self._renderer.update_scene(data, camera=self._cam, scene_option=self._opt)
        image = Image.fromarray(self._renderer.render())
        buff = BytesIO()
        image.save(buff, "JPEG", quality=80)
        vel = np.zeros(6)
        mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, chassis, vel, 1)
        counts = "".join(
            f" · {status[k]} {s}"
            for k, s in (("weed_hits", "weed strikes"), ("crop_hits", "crop strikes"))
            if k in status
        )
        mode = (
            f"{status['active_arm']} · learned RGB-D"
            if status.get("perception") == "neural"
            else "Eight arms · simulated detections"
        )
        with self._lock:
            self._jpeg = buff.getvalue()
            self._state = dict(
                ready=True,
                t=float(data.time),
                actual=float(vel[3]),
                counts=counts,
                mode=mode,
            )
