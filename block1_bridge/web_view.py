"""Headless view of the dual-arm sim in a web browser (MJPEG over HTTP).

Two panels side by side:
  left  - the simulation (follows /so101/armN/joint_command)
  right - the REAL arm(s), posed from /so101/armN/joint_state published by the Jetson
          follower (kinematics only, no physics). Grey text if no real data has arrived.
Open http://<host>:<port>/ in any browser.
"""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import mujoco
import numpy as np

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>SO-101 sim vs real</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px system-ui,sans-serif}
img{display:block;width:100%;max-width:1400px;margin:0 auto}p{text-align:center;margin:6px}</style>
</head><body><p>Left: simulation (commands) &nbsp;|&nbsp; Right: real arm (measured joint angles)</p>
<img src="/stream"></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "so101view"

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(PAGE)
        elif self.path.startswith("/latest.jpg"):
            jpg = self.server.view.latest()
            self.send_response(200 if jpg else 503)
            self.send_header("Content-Type", "image/jpeg")
            self.end_headers()
            if jpg:
                self.wfile.write(jpg)
        elif self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            last = None
            try:
                while True:
                    jpg = self.server.view.latest()
                    if jpg is not None and jpg is not last:
                        last = jpg
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)


class WebView:
    """Render on the sim thread (GL context lives there); serve from a background thread."""

    def __init__(self, model, set_camera, host="127.0.0.1", port=8090, width=640, height=480, fps=12):
        self.m = model
        self.r = mujoco.Renderer(model, height, width)
        self.cam = mujoco.MjvCamera()
        set_camera(self.cam)
        self.real = mujoco.MjData(model)
        self.period = 1.0 / fps
        self.next_t = 0.0
        self._jpg = None
        self._lock = threading.Lock()
        self.httpd = ThreadingHTTPServer((host, port), _Handler)
        self.httpd.daemon_threads = True
        self.httpd.view = self
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"

    def latest(self):
        with self._lock:
            return self._jpg

    def _label(self, img, text, color=(255, 255, 255)):
        cv2.putText(img, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    def maybe_render(self, sim_data, real_qpos_by_adr, lines):
        """real_qpos_by_adr: {qpos address: angle} from real joint_state (may be empty)."""
        now = time.monotonic()
        if now < self.next_t:
            return
        self.next_t = now + self.period
        self.r.update_scene(sim_data, self.cam)
        left = self.r.render()[:, :, ::-1].copy()
        self._label(left, "SIMULATION")
        self.real.qpos[:] = sim_data.qpos
        for adr, v in real_qpos_by_adr.items():
            self.real.qpos[adr] = v
        mujoco.mj_kinematics(self.m, self.real)
        self.r.update_scene(self.real, self.cam)
        right = self.r.render()[:, :, ::-1].copy()
        self._label(right, "REAL ARM (measured)" if real_qpos_by_adr else "REAL ARM - no joint_state yet",
                    (255, 255, 255) if real_qpos_by_adr else (150, 150, 150))
        img = np.hstack([left, right])
        y = img.shape[0] - 10 - 22 * (len(lines) - 1)
        for ln in lines:
            cv2.putText(img, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(img, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
            y += 22
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self._lock:
                self._jpg = buf.tobytes()

    def close(self):
        self.httpd.shutdown()
