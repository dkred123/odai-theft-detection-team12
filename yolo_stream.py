# -*- coding: utf-8 -*-
"""PC 브라우저로 영상 보기 (MJPEG over HTTP). SSH만 있어도 http://192.168.55.1:<port> 로 본다."""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Stream:
    def __init__(self, port=8080, extra_routes=None):
        self.jpg, self.cond = None, threading.Condition()
        me = self
        routes = extra_routes or {}

        class H(BaseHTTPRequestHandler):
            def log_message(self, *x):
                pass

            def do_GET(self):
                path = self.path.split('?')[0]
                if path in routes:
                    ctype, body = routes[path](self.path)
                    self.send_response(200)
                    self.send_header('Content-Type', ctype)
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path.startswith('/stream'):
                    self.send_response(200)
                    self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                    self.end_headers()
                    try:
                        while True:
                            with me.cond:
                                me.cond.wait(timeout=2)
                                j = me.jpg
                            if j:
                                self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                                 + str(len(j)).encode() + b'\r\n\r\n' + j + b'\r\n')
                    except (BrokenPipeError, ConnectionResetError):
                        return
                else:
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.end_headers()
                    self.wfile.write('<html><body style="margin:0;background:#111"><img src="/stream" style="width:100%"></body></html>'.encode())

        self.srv = ThreadingHTTPServer(('0.0.0.0', port), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def push(self, jpg):
        with self.cond:
            self.jpg = jpg
            self.cond.notify_all()
