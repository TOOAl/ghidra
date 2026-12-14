from __future__ import annotations

from tools import check_offline_readiness


def test_component_pass_does_not_claim_complete_portable_readiness(monkeypatch, capsys):
    monkeypatch.setattr(
        check_offline_readiness,
        "CHECKS",
        [("fixture component", lambda: (True, "ok"))],
    )

    assert check_offline_readiness.main([]) == 0
    output = capsys.readouterr().out

    assert "오프라인 구성요소 검사 1개 통과" in output
    assert "전체 포터블 이식" in output
    assert "준비가 완료되었습니다" not in output
