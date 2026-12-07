#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
인증 및 인가 모듈 (Authentication & Authorization)

OWASP Top 10 A01(취약한 접근 제어), A07(식별 및 인증 실패) 대응.

순수 Python 표준 라이브러리만 사용한다.
- API 키 기반 인증 (X-API-Key 헤더)
- JWT 형식 액세스 토큰 발급/검증 (HMAC-SHA256 서명)
- 역할 기반 접근 제어 (RBAC): admin, user
- 보안 토큰 생성 (secrets 모듈)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Optional

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------

# 서명 키 (운영 환경에서는 환경 변수에서 로드해야 함)
DEFAULT_SECRET_KEY = "dev-secret-key-change-in-production"

# 토큰 만료 시간 (초): 기본 1시간
DEFAULT_TOKEN_EXPIRE_SECONDS = 3600

# 역할 정의
ROLE_ADMIN = "admin"
ROLE_USER = "user"

# 엔드포인트별 필요 역할
ENDPOINT_ROLES: dict[str, set[str]] = {
    "/infer/nli": {ROLE_ADMIN, ROLE_USER},
    "/infer/sts": {ROLE_ADMIN, ROLE_USER},
    "/infer/sentiment": {ROLE_ADMIN, ROLE_USER},
    "/infer/pipeline": {ROLE_ADMIN, ROLE_USER},
    "/feedback": {ROLE_ADMIN, ROLE_USER},
    "/collaborate": {ROLE_ADMIN, ROLE_USER},
    "/collaborate/uncertainty": {ROLE_ADMIN, ROLE_USER},
    "/adaptation/retrain": {ROLE_ADMIN},
    "/adaptation/auto-retrain": {ROLE_ADMIN},
    "/adaptation/signal": {ROLE_ADMIN, ROLE_USER},
    "/health": set(),  # 인증 불필요
    "/model/info": {ROLE_ADMIN, ROLE_USER},
}

# ---------------------------------------------------------------------------
# 예외
# ---------------------------------------------------------------------------


class AuthenticationError(Exception):
    """인증 실패 예외."""


class AuthorizationError(Exception):
    """인가 실패 예외."""


# ---------------------------------------------------------------------------
# 토큰 유틸리티
# ---------------------------------------------------------------------------


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def make_signing_key(secret: str) -> bytes:
    """비밀번호에서 HMAC 서명 키를 파생한다."""
    return hashlib.sha256(secret.encode("utf-8")).digest()


def generate_api_key(prefix: str = "kb_") -> str:
    """보안 임의 API 키를 생성한다."""
    return prefix + secrets.token_urlsafe(32)


def hash_api_key(api_key: str) -> str:
    """API 키를 해시하여 저장한다."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# JWT (JSON Web Token) — HS256
# ---------------------------------------------------------------------------


def create_access_token(
    subject: str,
    role: str = ROLE_USER,
    secret_key: str = DEFAULT_SECRET_KEY,
    expire_seconds: int = DEFAULT_TOKEN_EXPIRE_SECONDS,
) -> str:
    """JWT 액세스 토큰을 생성한다.

    헤더와 페이로드는 Base64URL 인코딩된 JSON이며,
    서명은 HMAC-SHA256이다.
    """
    now = datetime.now(timezone.utc)
    exp = now + timedelta(seconds=expire_seconds)

    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": subject,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }

    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode())
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode())
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")

    key = make_signing_key(secret_key)
    signature = hmac.new(key, signing_input, hashlib.sha256).digest()
    sig_b64 = _b64url_encode(signature)

    return f"{header_b64}.{payload_b64}.{sig_b64}"


def verify_access_token(
    token: str,
    secret_key: str = DEFAULT_SECRET_KEY,
) -> dict:
    """JWT 액세스 토큰을 검증하고 페이로드를 반환한다.

    Raises:
        AuthenticationError: 토큰이 유효하지 않거나 만료된 경우
    """
    try:
        parts = token.split(".")
        if len(parts) != 3:
            raise AuthenticationError("잘못된 토큰 형식입니다.")

        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")

        key = make_signing_key(secret_key)
        expected_sig = hmac.new(key, signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)

        if not hmac.compare_digest(expected_sig, actual_sig):
            raise AuthenticationError("토큰 서명이 유효하지 않습니다.")

        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))

        exp = payload.get("exp")
        if exp is not None and int(exp) < int(time.time()):
            raise AuthenticationError("토큰이 만료되었습니다.")

        return payload

    except AuthenticationError:
        raise
    except Exception as exc:
        raise AuthenticationError(f"토큰 검증 실패: {exc}") from exc


# ---------------------------------------------------------------------------
# 사용자/토큰 저장소 (인메모리)
# ---------------------------------------------------------------------------


@dataclass
class AuthUser:
    """인증된 사용자 정보."""

    username: str
    role: str
    api_key_hash: Optional[str] = None
    is_active: bool = True
    created_at: float = field(default_factory=time.time)


class AuthStore:
    """인메모리 사용자 및 토큰 저장소.

    운영 환경에서는 데이터베이스나 Redis를 사용한다.
    """

    def __init__(self, secret_key: str = DEFAULT_SECRET_KEY):
        self._secret_key = secret_key
        self._users: dict[str, AuthUser] = {}
        self._api_keys: dict[str, str] = {}  # api_key_hash -> username
        self._revoked_tokens: set[str] = set()

    # -- 사용자 관리 -------------------------------------------------------

    def register_user(
        self,
        username: str,
        role: str = ROLE_USER,
        api_key: Optional[str] = None,
    ) -> Optional[str]:
        """사용자를 등록한다. api_key가 주어지지 않으면 자동 생성하여 반환한다."""
        if username in self._users:
            return None

        if api_key is None:
            api_key = generate_api_key("kb_")
        api_key_hash = hash_api_key(api_key)
        user = AuthUser(username=username, role=role, api_key_hash=api_key_hash)
        self._users[username] = user

        self._api_keys[api_key_hash] = username

        return api_key

    def get_user(self, username: str) -> Optional[AuthUser]:
        return self._users.get(username)

    def authenticate_api_key(self, api_key: str) -> Optional[AuthUser]:
        """API 키로 사용자를 인증한다."""
        key_hash = hash_api_key(api_key)
        username = self._api_keys.get(key_hash)
        if username is None:
            return None
        user = self._users.get(username)
        if user is None or not user.is_active:
            return None
        return user

    # -- 토큰 관리 ---------------------------------------------------------

    def issue_token(
        self,
        username: str,
        role: Optional[str] = None,
        expire_seconds: int = DEFAULT_TOKEN_EXPIRE_SECONDS,
    ) -> str:
        """사용자名으로 액세스 토큰을 발급한다."""
        user = self._users.get(username)
        if user is None or not user.is_active:
            raise AuthenticationError(f"사용자를 찾을 수 없습니다: {username}")
        role = role or user.role
        return create_access_token(
            subject=username,
            role=role,
            secret_key=self._secret_key,
            expire_seconds=expire_seconds,
        )

    def revoke_token(self, token: str) -> None:
        """토큰을 폐기 목록에 추가한다."""
        try:
            payload = verify_access_token(token, self._secret_key)
            jti = f"{payload.get('sub')}:{payload.get('iat')}"
            self._revoked_tokens.add(jti)
        except AuthenticationError:
            pass

    def is_token_revoked(self, token: str) -> bool:
        try:
            payload = verify_access_token(token, self._secret_key)
            jti = f"{payload.get('sub')}:{payload.get('iat')}"
            return jti in self._revoked_tokens
        except AuthenticationError:
            return True

    # -- 조회 --------------------------------------------------------------

    def all_users(self) -> list[AuthUser]:
        return list(self._users.values())


# 전역 인스턴스 (싱글톤)
auth_store = AuthStore()

# 기본 관리자 계정 자동 생성 (운영 환경에서는 제거하고 환경 변수로 설정)
auth_store.register_user("admin", role=ROLE_ADMIN, api_key=generate_api_key("kb_admin_"))
auth_store.register_user("user", role=ROLE_USER, api_key=generate_api_key("kb_user_"))

__all__ = [
    "AuthenticationError",
    "AuthorizationError",
    "AuthUser",
    "AuthStore",
    "auth_store",
    "create_access_token",
    "verify_access_token",
    "generate_api_key",
    "hash_api_key",
    "ROLE_ADMIN",
    "ROLE_USER",
    "ENDPOINT_ROLES",
]
