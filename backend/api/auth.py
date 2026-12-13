"""Password access for a single operator on the local or hosted workbench."""

import os
from collections import OrderedDict
from hmac import compare_digest
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

COOKIE = "phiusiil_session"
SESSION_SECONDS = 8 * 60 * 60
ATTEMPT_WINDOW = 60
MAX_FAILURES = 8
LOCAL_ORIGINS = {
    f"http://{host}:{port}"
    for host in ("localhost", "127.0.0.1")
    for port in (5173, 8000, 4173)
}


class Credentials(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class AccessControl:
    def __init__(self, password: str | None, origin: str | None = None):
        if password is not None and not 16 <= len(password) <= 256:
            raise ValueError("APP_PASSWORD must be between 16 and 256 characters.")
        self.password = password.encode() if password else None
        self.origins = {origin} if origin else LOCAL_ORIGINS
        self.secure = bool(origin and urlsplit(origin).scheme == "https")
        if origin and not self.secure and origin not in LOCAL_ORIGINS:
            raise ValueError("APP_ORIGIN must use HTTPS for a public deployment.")
        # Tokens expire on restart because the server keeps sessions in memory.
        self.sessions: dict[str, float] = {}
        self.failures: OrderedDict[str, tuple[float, int]] = OrderedDict()
        self.lock = Lock()

    @classmethod
    def from_environment(cls) -> "AccessControl":
        backend = Path(__file__).resolve().parents[1]
        load_dotenv(backend / ".env")
        load_dotenv(backend.parent / ".env")
        return cls(
            os.getenv("APP_PASSWORD") or None,
            (os.getenv("APP_ORIGIN") or "").rstrip("/") or None,
        )

    def valid(self, token: str | None) -> bool:
        with self.lock:
            return self.sessions.get(token or "", 0) > monotonic()

    def login(self, ip: str, password: str) -> tuple[int, str]:
        with self.lock:
            now = monotonic()
            expires, attempts = self.failures.get(ip, (0, 0))
            if expires <= now:
                expires, attempts = now + ATTEMPT_WINDOW, 0
            if attempts >= MAX_FAILURES:
                return 429, "Too many login attempts. Try again in a minute."
            if self.password is None or not compare_digest(
                self.password, password.encode()
            ):
                self.failures[ip] = (expires, attempts + 1)
                self.failures.move_to_end(ip)
                if len(self.failures) > 1024:
                    self.failures.popitem(last=False)
                return 401, "Incorrect password."
            # Reclaim expired sessions before issuing another token.
            self.failures.pop(ip, None)
            self.sessions = {
                key: expiration
                for key, expiration in self.sessions.items()
                if expiration > now
            }
            if len(self.sessions) >= 32:
                del self.sessions[next(iter(self.sessions))]
            token = token_urlsafe(32)
            self.sessions[token] = now + SESSION_SECONDS
            return 200, token

    def logout(self, token: str | None) -> None:
        with self.lock:
            self.sessions.pop(token or "", None)


def install_auth(app: FastAPI, access: AccessControl) -> None:
    public = {"/api/auth/session", "/api/auth/login"}

    @app.middleware("http")
    async def require_session(request: Request, call_next):
        path = request.url.path
        protected = path.startswith("/api/") or path in {
            "/docs",
            "/redoc",
            "/openapi.json",
            "/docs/oauth2-redirect",
        }
        if not protected:
            return await call_next(request)
        # The frontend and API share an origin. Check browser writes for CSRF.
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin is not None and origin not in access.origins:
                return JSONResponse(
                    {"detail": "Request origin is not allowed."}, status_code=403
                )
        if path not in public and not access.valid(request.cookies.get(COOKIE)):
            return JSONResponse(
                {"detail": "Sign in to continue."},
                status_code=401,
                headers={"Cache-Control": "no-store"},
            )
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/auth/session")
    async def session(request: Request):
        return {
            "authenticated": access.valid(request.cookies.get(COOKIE)),
            "configured": access.password is not None,
        }

    @app.post("/api/auth/login")
    async def login(body: Credentials, request: Request):
        if access.password is None:
            return JSONResponse(
                {"detail": "The operator password is not configured."}, status_code=503
            )
        status, detail = access.login(
            request.client.host if request.client else "unknown", body.password
        )
        if status != 200:
            headers = {"Retry-After": str(ATTEMPT_WINDOW)} if status == 429 else None
            return JSONResponse({"detail": detail}, status_code=status, headers=headers)
        access.logout(request.cookies.get(COOKIE))
        response = JSONResponse({"authenticated": True})
        response.set_cookie(
            COOKIE,
            detail,
            max_age=SESSION_SECONDS,
            httponly=True,
            secure=access.secure,
            samesite="strict",
        )
        return response

    @app.post("/api/auth/logout")
    async def logout(request: Request):
        access.logout(request.cookies.get(COOKIE))
        response = JSONResponse({"authenticated": False})
        response.delete_cookie(
            COOKIE, secure=access.secure, httponly=True, samesite="strict"
        )
        return response
