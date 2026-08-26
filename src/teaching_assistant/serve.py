"""Serve the output directory over HTTP so study material is reachable on the LAN."""

from __future__ import annotations

import functools
import logging
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

log = logging.getLogger(__name__)


class _Handler(SimpleHTTPRequestHandler):
    """Static files, with Markdown served as readable text rather than a download."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".md": "text/plain; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".csv": "text/csv; charset=utf-8",
    }

    def log_message(self, fmt: str, *args) -> None:  # pragma: no cover - noise control
        log.debug("%s - %s", self.address_string(), fmt % args)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def serve(directory: Path, host: str = "0.0.0.0", port: int = 877) -> None:
    """Block, serving ``directory``. There is no authentication - keep it on a trusted network."""
    directory.mkdir(parents=True, exist_ok=True)
    handler = functools.partial(_Handler, directory=str(directory))
    server = ThreadingHTTPServer((host, port), handler)
    log.info("serving %s at http://%s:%d/", directory, host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover
        pass
    finally:
        server.server_close()
