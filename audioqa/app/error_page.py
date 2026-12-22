from __future__ import annotations

import html
import http.server
import threading
import webbrowser

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Audio Q&amp;A could not start</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ margin: 0; min-height: 100dvh; display: grid; place-items: center; font: 17px/27px system-ui, sans-serif;
  background: light-dark(#fff, #17181c); color: light-dark(#15161a, #f2f2ef); }}
main {{ width: min(600px, 100vw - 48px); overflow-wrap: anywhere; }}
h1 {{ font-size: 30px; line-height: 36px; }}
</style>
<main>
<h1>Audio Q&amp;A could not start</h1>
<p role="alert">{message}</p>
</main>
</html>
"""


def show(message: str, wait_s: float = 30) -> bool:
    page = PAGE.format(message=html.escape(message)).encode()
    seen = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            found = self.path == "/"
            body = page if found else b""
            self.send_response(200 if found else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            if found:
                seen.set()

        def log_message(self, *_) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        return webbrowser.open(f"http://127.0.0.1:{server.server_port}/") and seen.wait(wait_s)
    finally:
        server.shutdown()
        server.server_close()
