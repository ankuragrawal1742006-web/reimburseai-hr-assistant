"""Vercel ASGI entry point for the demo API."""
import os
import secrets
import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Vercel functions are read-only except for /tmp. Keep demo state per warm instance.
os.environ.setdefault("DATABASE_PATH", "/tmp/reimburseai-demo.sqlite3")
os.environ.setdefault("UPLOAD_DIR", "/tmp/reimburseai-demo-uploads")
os.environ.setdefault("AUTH_SECRET", secrets.token_urlsafe(48))

from backend.main import app as fastapi_app  # noqa: E402
fastapi_app.mount("/", StaticFiles(directory=str(ROOT / "frontend" / "dist"), html=True), name="frontend")


async def app(scope, receive, send):
    """Restore the original URL path passed through Vercel's rewrite query."""
    if scope["type"] == "http":
        pairs = parse_qsl(scope.get("query_string", b"").decode(), keep_blank_values=True)
        routed_path = next((value for key, value in pairs if key == "__path"), None)
        if routed_path:
            scope = dict(scope)
            scope["path"] = routed_path
            scope["raw_path"] = routed_path.encode()
            scope["query_string"] = urlencode([(key, value) for key, value in pairs if key != "__path"]).encode()
    await fastapi_app(scope, receive, send)
