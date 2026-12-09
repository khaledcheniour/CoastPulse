"""Serve the CoastPulse smartphone app to a phone on the same Wi-Fi.

    python deploy/smartphone/serve.py            # https://<laptop-ip>:8443  (+ QR code in the terminal)

* HTTPS (self-signed certificate, created once in deploy/smartphone/.cert/): phone browsers only allow the
  camera on secure pages. The phone shows a warning the first time -> "Advanced" -> "Proceed".
* COOP/COEP headers: make the page "cross-origin isolated", which lets ONNX Runtime Web use all CPU cores.
* The laptop only delivers the files. The model runs ON THE PHONE (WebGPU or WebAssembly), so after the page
  has loaded you can switch the phone to airplane mode and keep measuring.
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.server
import ipaddress
import socket
import ssl
import sys
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
CERT_DIR = HERE / ".cert"


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the Wi-Fi interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def make_cert(ip: str) -> tuple[Path, Path]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    CERT_DIR.mkdir(exist_ok=True)
    crt, key = CERT_DIR / f"cert_{ip}.pem", CERT_DIR / f"key_{ip}.pem"
    if crt.exists() and key.exists():
        return crt, key
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "CoastPulse local")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1))
            .not_valid_after(now + dt.timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost"),
                                                        x509.IPAddress(ipaddress.ip_address(ip)),
                                                        x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)
            .sign(k, hashes.SHA256()))
    crt.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                    serialization.NoEncryption()))
    return crt, key


class TLSServer(http.server.ThreadingHTTPServer):
    """HTTPS server whose TLS handshake runs in each connection's own thread.

    Wrapping the listening socket (the usual recipe) makes accept() do the handshake in the main loop: one phone
    connection that stalls mid-handshake (weak Wi-Fi, tab closed) then blocks every other request. Here accept() is
    plain and a stalled client only times out its own thread."""
    daemon_threads = True
    allow_reuse_address = False  # on Windows SO_REUSEADDR lets a second server bind the same port silently

    def __init__(self, addr, handler, ctx: ssl.SSLContext | None):
        self.ctx = ctx
        super().__init__(addr, handler)

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows: refuse to start if the port is already taken
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def finish_request(self, request, client_address):
        request.settimeout(20)
        if self.ctx is not None:
            try:
                request = self.ctx.wrap_socket(request, server_side=True)
            except (ssl.SSLError, OSError):  # e.g. the phone has not accepted the certificate yet
                request.close()
                return
        self.RequestHandlerClass(request, client_address, self)


class Handler(http.server.SimpleHTTPRequestHandler):
    timeout = 30  # an idle keep-alive connection frees its thread
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".wasm": "application/wasm", ".mjs": "text/javascript", ".js": "text/javascript",
                      ".onnx": "application/octet-stream", ".json": "application/json"}

    def do_GET(self):
        if self.path.startswith("/fetch?"):
            return self.fetch_image()
        return super().do_GET()

    def fetch_image(self):
        """Download a web image for the app (GET /fetch?url=...). The page is cross-origin isolated (needed for
        multi-threaded inference), so it cannot load images from other sites itself; the laptop fetches them and
        serves them same-origin. Only http(s) images up to 15 MB."""
        import urllib.parse, urllib.request
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        url = (q.get("url") or [""])[0].strip()
        p = urllib.parse.urlsplit(url)
        if "imgurl" in urllib.parse.parse_qs(p.query):  # Google Images result link -> the image itself
            url = urllib.parse.parse_qs(p.query)["imgurl"][0]; p = urllib.parse.urlsplit(url)
        if p.scheme not in ("http", "https") or not p.netloc:
            return self.fail(400, "not an http(s) link")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (CoastPulse local demo)", "Accept": "image/*"})
            with urllib.request.urlopen(req, timeout=12) as r:
                ctype = r.headers.get("Content-Type", "").split(";")[0].strip()
                data = r.read(15 * 2 ** 20 + 1)
        except Exception as e:
            return self.fail(502, f"download failed ({getattr(e, 'code', '') or e.__class__.__name__})")
        if not ctype.startswith("image/"):
            return self.fail(415, f"the link is a web page ({ctype or 'unknown type'}), not an image")
        if len(data) > 15 * 2 ** 20:
            return self.fail(413, "image larger than 15 MB")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def fail(self, code, msg):
        body = msg.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        if " 200 " not in (fmt % args) and " 304 " not in (fmt % args):
            sys.stderr.write("  " + fmt % args + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--http", action="store_true", help="plain HTTP (camera then only works on localhost)")
    ap.add_argument("--no-qr", dest="qr", action="store_false", help="do not open the QR code image")
    a = ap.parse_args()
    ip = lan_ip()
    ctx, scheme = None, "http"
    if not a.http:
        crt, key = make_cert(ip)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(crt, key)
        scheme = "https"
    try:
        server = TLSServer(("0.0.0.0", a.port), partial(Handler, directory=str(HERE)), ctx)
    except OSError:
        sys.exit(f"\n  Port {a.port} is already in use: the app server is probably already running in another window.\n"
                 f"  Close that window (or Ctrl+C there), or start this one with --port {a.port + 1}.\n")
    url = f"{scheme}://{ip}:{a.port}/"
    print("\n  CoastPulse smartphone app")
    print(f"  On the phone (same Wi-Fi), open:  {url}")
    print(f"  On this laptop:                   {scheme}://localhost:{a.port}/\n")
    try:  # QR code: saved as an image (opened on Windows) and, if the console allows it, printed
        import qrcode
        png = CERT_DIR.parent / "qr_phone_link.png"
        CERT_DIR.mkdir(exist_ok=True)
        try:
            qrcode.make(url, box_size=12, border=3).save(png)
        except OSError:  # previous QR image still open (locked) in a viewer: write a second copy
            png = png.with_name("qr_phone_link_2.png")
            qrcode.make(url, box_size=12, border=3).save(png)
        print(f"  QR code to scan with the phone: {png}")
        if a.qr and hasattr(__import__("os"), "startfile"):
            try:
                __import__("os").startfile(png)
            except OSError:
                pass  # no image viewer associated: open the file by hand
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            q = qrcode.QRCode(border=1)
            q.add_data(url)
            q.print_ascii(invert=True)
        except Exception:
            pass
    except Exception as e:  # qrcode / pillow missing: the URL above is enough
        print(f"  (no QR code: {e})")
    print("  First visit: the phone warns about the certificate -> 'Advanced' -> 'Proceed to ...'.")
    print("  Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
