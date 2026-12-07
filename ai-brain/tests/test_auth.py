#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
인증 및 인가 모듈 테스트
"""

from __future__ import annotations

import time

import pytest

from brain_engine.auth import (
    AuthenticationError,
    AuthorizationError,
    AuthStore,
    create_access_token,
    verify_access_token,
    generate_api_key,
    hash_api_key,
    ROLE_ADMIN,
    ROLE_USER,
)


def test_generate_api_key_format():
    """API 키는 접두어로 시작하고 충분한 길이를 가져야 함."""
    key = generate_api_key("kb_")
    assert key.startswith("kb_")
    assert len(key) > 10

    # 두 번 호출하면 다른 키가 나와야 함
    assert generate_api_key("kb_") != generate_api_key("kb_")


def test_hash_api_key_deterministic():
    """동일한 API 키는 동일한 해시를 생성해야 함."""
    h1 = hash_api_key("test-key-123")
    h2 = hash_api_key("test-key-123")
    assert h1 == h2
    assert h1 != "test-key-123"  # 평문 노출 안 됨


def test_auth_store_register_and_authenticate():
    """사용자 등록과 API 키 인증."""
    store = AuthStore(secret_key="test-secret")
    api_key = store.register_user("alice", role=ROLE_USER)
    assert api_key is not None

    user = store.authenticate_api_key(api_key)
    assert user is not None
    assert user.username == "alice"
    assert user.role == ROLE_USER

    # 잘못된 키는 None 반환
    assert store.authenticate_api_key("wrong-key") is None


def test_auth_store_register_duplicate():
    """중복 사용자 등록은 None 반환."""
    store = AuthStore(secret_key="test-secret")
    store.register_user("bob", role=ROLE_USER)
    assert store.register_user("bob", role=ROLE_ADMIN) is None


def test_create_and_verify_token():
    """토큰 생성과 검증."""
    token = create_access_token("alice", role=ROLE_USER, secret_key="test-secret")
    assert isinstance(token, str)
    assert token.count(".") == 2  # header.payload.signature

    payload = verify_access_token(token, secret_key="test-secret")
    assert payload["sub"] == "alice"
    assert payload["role"] == ROLE_USER
    assert "iat" in payload
    assert "exp" in payload


def test_verify_token_wrong_secret():
    """잘못된 비밀키로는 검증 실패."""
    token = create_access_token("alice", role=ROLE_USER, secret_key="secret-a")
    with pytest.raises(AuthenticationError):
        verify_access_token(token, secret_key="secret-b")


def test_verify_token_tampered():
    """위조된 토큰은 검증 실패."""
    token = create_access_token("alice", role=ROLE_USER, secret_key="test-secret")
    parts = token.split(".")
    parts[1] = "tampered-payload"
    tampered = ".".join(parts)
    with pytest.raises(AuthenticationError):
        verify_access_token(tampered, secret_key="test-secret")


def test_verify_token_expired():
    """만료된 토큰은 검증 실패."""
    token = create_access_token(
        "alice", role=ROLE_USER, secret_key="test-secret", expire_seconds=-1
    )
    # 즉시 만료되므로 약간 대기 후 검증
    time.sleep(0.01)
    with pytest.raises(AuthenticationError):
        verify_access_token(token, secret_key="test-secret")


def test_auth_store_issue_token():
    """인증 저장소에서 토큰 발급."""
    store = AuthStore(secret_key="test-secret")
    store.register_user("carol", role=ROLE_ADMIN)

    token = store.issue_token("carol")
    payload = verify_access_token(token, secret_key="test-secret")
    assert payload["sub"] == "carol"
    assert payload["role"] == ROLE_ADMIN

    # 존재하지 않는 사용자
    with pytest.raises(AuthenticationError):
        store.issue_token("nonexistent")


def test_auth_store_revoke_token():
    """토큰 폐기."""
    store = AuthStore(secret_key="test-secret")
    store.register_user("dave", role=ROLE_USER)
    token = store.issue_token("dave")

    assert not store.is_token_revoked(token)
    store.revoke_token(token)
    assert store.is_token_revoked(token)


def test_default_auth_store_has_admin():
    """기본 인증 저장소에 관리자 계정이 있음."""
    from brain_engine.auth import auth_store

    admin = auth_store.get_user("admin")
    assert admin is not None
    assert admin.role == ROLE_ADMIN


def test_role_constants():
    """역할 상수 정의 확인."""
    assert ROLE_ADMIN == "admin"
    assert ROLE_USER == "user"
