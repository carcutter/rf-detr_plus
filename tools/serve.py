# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Tiny static file server for the dataset viewer and HTML reports.

A thin wrapper around ``http.server`` so the static ``tools/viewer/index.html``
and ``reports/<...>/report.html`` pages can load local images — ``file://``
blocks those reads via CORS. Serves from the repo root by default so the
``data/...`` image paths in ``manifest.json`` resolve as ``/data/...``.

Example:
    uv run python tools/serve.py --open
"""

import argparse
import functools
import http.server
import os
import socket
import socketserver
import webbrowser
from pathlib import Path

_DEFAULT_PORT = 8765


def find_free_port(start: int = _DEFAULT_PORT, span: int = 50) -> int:
    """Return the first free TCP port in ``[start, start + span)``.

    Args:
        start: First port to probe.
        span: Number of consecutive ports to try.

    Returns:
        An available port number.

    Raises:
        RuntimeError: If no free port is found in the range.
    """
    for port in range(start, start + span):
        with socket.socket() as s:
            try:
                s.bind(("", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free port in [{start}, {start + span})")


def main() -> None:
    """Parse arguments and serve the repo root until interrupted."""
    parser = argparse.ArgumentParser(description="Serve the dataset viewer and HTML reports over HTTP.")
    parser.add_argument("--port", type=int, default=None, help=f"Port (default: first free from {_DEFAULT_PORT}).")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Directory to serve (default: cwd).")
    parser.add_argument("--open", action="store_true", help="Open the dataset viewer in the default browser.")
    args = parser.parse_args()

    port = args.port or find_free_port()
    os.chdir(args.root)
    print(f"Serving {args.root.resolve()}")
    print(f"Dataset viewer: http://localhost:{port}/tools/viewer/")
    print(f"Reports:        http://localhost:{port}/reports/")
    if args.open:
        webbrowser.open(f"http://localhost:{port}/tools/viewer/")

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(args.root))
    with socketserver.TCPServer(("", port), handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down.")


if __name__ == "__main__":
    main()
