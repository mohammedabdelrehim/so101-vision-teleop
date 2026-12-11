"""Minimal low-latency reader for HTTP MJPEG streams (e.g. the IP Webcam app at /video).

OpenCV's FFmpeg reader keeps a few frames of its own buffer on network streams; this reads
the multipart stream directly and decodes each JPEG as soon as its last byte arrives, keeping
only the newest. Same interface as LatestFrameCapture (start/read/read_with_ts/isOpened/release).
"""
import socket
import threading
import time
from urllib.parse import urlparse

import cv2
import numpy as np


class MjpegCapture:
    def __init__(self, url, timeout=5.0):
        self.url = url
        self.timeout = timeout
        self._lock = threading.Lock()
        self._frame, self._ts = None, 0.0
        self._running = False
        self._thread = None
        self._sock = None
        self.ok = False
        self._connect()

    def _connect(self):
        u = urlparse(self.url)
        try:
            s = socket.create_connection((u.hostname, u.port or 80), timeout=self.timeout)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            path = (u.path or "/") + (("?" + u.query) if u.query else "")
            s.sendall(f"GET {path} HTTP/1.1\r\nHost: {u.hostname}\r\nConnection: keep-alive\r\n\r\n".encode())
            self._sock, self._buf = s, b""
            head = self._read_until(b"\r\n\r\n")
            self.ok = head is not None and b" 200 " in head.split(b"\r\n", 1)[0]
        except OSError:
            self.ok = False

    def _read_until(self, marker):
        while marker not in self._buf:
            chunk = self._sock.recv(65536)
            if not chunk:
                return None
            self._buf += chunk
        i = self._buf.index(marker) + len(marker)
        out, self._buf = self._buf[:i], self._buf[i:]
        return out

    def _read_n(self, n):
        while len(self._buf) < n:
            chunk = self._sock.recv(max(65536, n - len(self._buf)))
            if not chunk:
                return None
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _loop(self):
        while self._running:
            try:
                head = self._read_until(b"\r\n\r\n")       # part headers (after the boundary line)
                if head is None:
                    raise OSError("stream closed")
                n = None
                for line in head.split(b"\r\n"):
                    if line.lower().startswith(b"content-length:"):
                        n = int(line.split(b":", 1)[1])
                if n is None:                                # no length: find the JPEG end marker
                    data = self._read_until(b"\xff\xd9")
                else:
                    data = self._read_n(n)
                if data is None:
                    raise OSError("stream closed")
                t = time.monotonic()                         # arrival time of the whole frame
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    with self._lock:
                        self._frame, self._ts = img, t
            except (OSError, ValueError):
                if not self._running:
                    break
                time.sleep(0.5)
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._connect()

    def start(self):
        if not self._running and self.ok:
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def isOpened(self):
        return self.ok

    def read(self):
        with self._lock:
            return (False, None) if self._frame is None else (True, self._frame.copy())

    def read_with_ts(self):
        with self._lock:
            return (False, None, 0.0) if self._frame is None else (True, self._frame.copy(), self._ts)

    def release(self):
        self._running = False
        try:
            if self._sock:
                self._sock.shutdown(socket.SHUT_RDWR)
                self._sock.close()
        except OSError:
            pass
        if self._thread:
            self._thread.join(timeout=1.0)
