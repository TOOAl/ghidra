"""
사회적 상호작용 모델링 모듈 (Social Interaction Modeling)

다중 에이전트 간 지식 공유, 메시지 보드, 협업/경쟁 시뮬레이션을 제공한다.

순수 Python 구현, 외부 의존 없음.

주요 구성요소:
  - Agent: 개별 두뇌 에이전트 (고유 ID, 지식 베이스, 평판)
  - MessageBoard: 에이전트 간 메시지 교환 게시판
  - KnowledgeSharing: 에이전트 간 지식 조각 공유 및 병합
  - SocialNetwork: 에이전트 간 관계 맵 (신뢰, 영향력)
  - CollaborationSession: 공동 문제 해결 세션
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class AgentProfile:
    """에이전트 프로필."""

    agent_id: str
    name: str
    specialization: str = "general"
    reputation: float = 0.5  # 0.0~1.0, 커뮤니티 내 평판
    trust_score: float = 0.5  # 0.0~1.0, 다른 에이전트들이 이 에이전트를 신뢰하는 정도
    knowledge_contribution_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)

    def update_reputation(self, delta: float) -> None:
        """평판 업데이트."""
        self.reputation = max(0.0, min(1.0, self.reputation + delta))
        self.last_active = time.time()


@dataclass
class Message:
    """에이전트 간 메시지."""

    message_id: str
    sender_id: str
    receiver_id: Optional[str]  # None이면 브로드캐스트
    content: str
    message_type: str = "knowledge_share"  # knowledge_share, query, response, collaboration
    timestamp: float = field(default_factory=time.time)
    read: bool = False
    priority: int = 1  # 1=낮음, 5=높음


class MessageBoard:
    """
    에이전트 간 메시지 교환 게시판.

    에이전트들이 메시지를 게시하고, 다른 에이전트들이 조회·응답할 수 있다.
    """

    def __init__(self) -> None:
        self.messages: list[Message] = []
        self.message_index: dict[str, Message] = {}
        self.unread_count: dict[str, int] = {}  # receiver_id -> unread count

    def post(
        self,
        sender_id: str,
        content: str,
        message_type: str = "knowledge_share",
        receiver_id: Optional[str] = None,
        priority: int = 1,
    ) -> str:
        """메시지를 게시."""
        msg_id = f"msg_{uuid.uuid4().hex[:8]}"
        msg = Message(
            message_id=msg_id,
            sender_id=sender_id,
            receiver_id=receiver_id,
            content=content,
            message_type=message_type,
            priority=priority,
        )
        self.messages.append(msg)
        self.message_index[msg_id] = msg

        if receiver_id is not None:
            self.unread_count[receiver_id] = self.unread_count.get(receiver_id, 0) + 1

        return msg_id

    def get_messages(
        self,
        agent_id: str,
        unread_only: bool = False,
        message_type: Optional[str] = None,
        limit: int = 50,
    ) -> list[Message]:
        """에이전트가 수신할 메시지를 조회."""
        results = []
        for msg in self.messages:
            # 브로드캐스트(None) 또는 자신에게 온 메시지
            if msg.receiver_id is None or msg.receiver_id == agent_id:
                if unread_only and msg.read:
                    continue
                if message_type is not None and msg.message_type != message_type:
                    continue
                results.append(msg)

        # 우선순위 순, 시간 순으로 정렬
        results.sort(key=lambda m: (-m.priority, m.timestamp))
        return results[:limit]

    def mark_read(self, message_id: str, agent_id: str) -> bool:
        """메시지를 읽음으로 표시."""
        msg = self.message_index.get(message_id)
        if msg is None:
            return False
        if msg.receiver_id is not None and msg.receiver_id != agent_id:
            return False
        if not msg.read:
            msg.read = True
            if msg.receiver_id is not None:
                self.unread_count[msg.receiver_id] = max(
                    0, self.unread_count.get(msg.receiver_id, 0) - 1
                )
        return True

    def get_unread_count(self, agent_id: str) -> int:
        """읽지 않은 메시지 수를 반환."""
        return self.unread_count.get(agent_id, 0)


class KnowledgeSharing:
    """
    에이전트 간 지식 조각 공유 및 병합.

    한 에이전트가 학습한 패턴을 다른 에이전트와 공유하고,
    중복 제거 및 신뢰도 가중 병합을 수행한다.
    """

    def __init__(self) -> None:
        self.shared_patterns: dict[str, list[dict]] = {}  # var_name -> list of shared patterns
        self.share_history: list[dict] = []

    def share_pattern(
        self,
        sender_id: str,
        var_name: str,
        value: str,
        confidence: float,
        source_text: str,
        lang: str = "ko",
    ) -> str:
        """패턴을 공유."""
        share_id = f"share_{uuid.uuid4().hex[:8]}"
        pattern = {
            "share_id": share_id,
            "sender_id": sender_id,
            "var_name": var_name,
            "value": value,
            "confidence": confidence,
            "source_text": source_text,
            "lang": lang,
            "shared_at": time.time(),
            "used_by": [],  # 이 패턴을 사용한 에이전트 ID 목록
        }

        if var_name not in self.shared_patterns:
            self.shared_patterns[var_name] = []
        self.shared_patterns[var_name].append(pattern)

        self.share_history.append(
            {
                "share_id": share_id,
                "sender_id": sender_id,
                "var_name": var_name,
                "value": value,
                "shared_at": time.time(),
            }
        )

        return share_id

    def get_shared_patterns(
        self,
        var_name: str,
        min_confidence: float = 0.5,
        exclude_sender: Optional[str] = None,
    ) -> list[dict]:
        """공유된 패턴을 조회."""
        patterns = self.shared_patterns.get(var_name, [])
        results = []
        for p in patterns:
            if p["confidence"] >= min_confidence:
                if exclude_sender is not None and p["sender_id"] == exclude_sender:
                    continue
                results.append(p)
        results.sort(key=lambda x: x["confidence"], reverse=True)
        return results

    def merge_pattern(
        self,
        receiver_id: str,
        var_name: str,
        value: str,
        confidence: float,
        source_text: str,
        lang: str = "ko",
    ) -> dict:
        """
        공유된 패턴을 자신의 지식 베이스에 병합.

        Returns:
            병합 결과 딕셔너리
        """
        # 기존에 같은 값이 있는지 확인
        existing = self.shared_patterns.get(var_name, [])
        for p in existing:
            if p["value"] == value:
                # 이미 존재하면 신뢰도 가중 평균으로 업데이트
                p["confidence"] = 0.7 * p["confidence"] + 0.3 * confidence
                if receiver_id not in p["used_by"]:
                    p["used_by"].append(receiver_id)
                return {
                    "action": "updated",
                    "share_id": p["share_id"],
                    "new_confidence": p["confidence"],
                }

        # 새로 추가
        share_id = self.share_pattern(
            sender_id=receiver_id,  # 자기 자신도 공유자로 기록
            var_name=var_name,
            value=value,
            confidence=confidence,
            source_text=source_text,
            lang=lang,
        )
        existing_pattern = self.shared_patterns[var_name][-1]
        existing_pattern["used_by"].append(receiver_id)

        return {
            "action": "added",
            "share_id": share_id,
            "new_confidence": confidence,
        }

    def get_stats(self) -> dict:
        """공유 통계를 반환."""
        total_patterns = sum(len(v) for v in self.shared_patterns.values())
        return {
            "total_shared_patterns": total_patterns,
            "vars_shared": len(self.shared_patterns),
            "total_shares": len(self.share_history),
        }


class SocialNetwork:
    """
    에이전트 간 관계 맵.

    신뢰도, 영향력, 상호 작용 빈도를 추적한다.
    """

    def __init__(self) -> None:
        self.agents: dict[str, AgentProfile] = {}
        self.trust_matrix: dict[str, dict[str, float]] = {}  # trust_matrix[a][b] = a가 b를 신뢰하는 정도
        self.interaction_count: dict[str, dict[str, int]] = {}

    def register_agent(
        self,
        agent_id: str,
        name: str,
        specialization: str = "general",
    ) -> None:
        """에이전트를 등록."""
        self.agents[agent_id] = AgentProfile(
            agent_id=agent_id,
            name=name,
            specialization=specialization,
        )
        if agent_id not in self.trust_matrix:
            self.trust_matrix[agent_id] = {}
        if agent_id not in self.interaction_count:
            self.interaction_count[agent_id] = {}

    def set_trust(
        self,
        from_agent: str,
        to_agent: str,
        trust_value: float,
    ) -> None:
        """에이전트 간 신뢰도를 설정."""
        if from_agent not in self.trust_matrix:
            self.trust_matrix[from_agent] = {}
        self.trust_matrix[from_agent][to_agent] = max(0.0, min(1.0, trust_value))

    def get_trust(
        self,
        from_agent: str,
        to_agent: str,
    ) -> float:
        """에이전트 간 신뢰도를 조회."""
        return self.trust_matrix.get(from_agent, {}).get(to_agent, 0.5)

    def record_interaction(
        self,
        agent_a: str,
        agent_b: str,
        success: bool = True,
    ) -> None:
        """두 에이전트 간의 상호 작용을 기록."""
        for a, b in [(agent_a, agent_b), (agent_b, agent_a)]:
            if a not in self.interaction_count:
                self.interaction_count[a] = {}
            self.interaction_count[a][b] = self.interaction_count[a].get(b, 0) + 1

        # 성공하면 상호 신뢰도 상승, 실패하면 하락
        delta = 0.02 if success else -0.02
        if agent_a in self.trust_matrix and agent_b in self.trust_matrix.get(agent_a, {}):
            self.trust_matrix[agent_a][agent_b] = max(
                0.0, min(1.0, self.trust_matrix[agent_a][agent_b] + delta)
            )
        if agent_b in self.trust_matrix and agent_a in self.trust_matrix.get(agent_b, {}):
            self.trust_matrix[agent_b][agent_a] = max(
                0.0, min(1.0, self.trust_matrix[agent_b][agent_a] + delta)
            )

        # 평판 업데이트
        if agent_a in self.agents:
            self.agents[agent_a].update_reputation(delta * 0.5)
        if agent_b in self.agents:
            self.agents[agent_b].update_reputation(delta * 0.5)

    def get_trusted_agents(
        self,
        agent_id: str,
        min_trust: float = 0.6,
    ) -> list[str]:
        """특정 에이전트가 신뢰하는 에이전트 목록을 반환."""
        trusted = self.trust_matrix.get(agent_id, {})
        return [
            aid for aid, trust in trusted.items()
            if trust >= min_trust
        ]

    def get_stats(self) -> dict:
        """소셜 네트워크 통계를 반환."""
        total_trust = 0.0
        count = 0
        for a, trusts in self.trust_matrix.items():
            for b, t in trusts.items():
                if a != b:
                    total_trust += t
                    count += 1
        avg_trust = total_trust / max(count, 1)

        return {
            "total_agents": len(self.agents),
            "avg_trust": round(avg_trust, 3),
            "total_interactions": sum(
                sum(v.values()) for v in self.interaction_count.values()
            ),
        }


class CollaborationSession:
    """
    공동 문제 해결 세션.

    여러 에이전트가 함께 문제를 해결하는 세션을 관리한다.
    """

    def __init__(
        self,
        session_id: str,
        problem_text: str,
        participant_ids: list[str],
    ) -> None:
        self.session_id = session_id
        self.problem_text = problem_text
        self.participant_ids = participant_ids
        self.created_at = time.time()
        self.status = "active"  # active, completed, failed
        self.contributions: list[dict] = []  # 에이전트별 기여 기록
        self.final_result: Optional[str] = None
        self.final_confidence: float = 0.0

    def add_contribution(
        self,
        agent_id: str,
        contribution_type: str,
        content: str,
        confidence: float,
    ) -> None:
        """에이전트의 기여를 기록."""
        self.contributions.append(
            {
                "agent_id": agent_id,
                "type": contribution_type,
                "content": content,
                "confidence": confidence,
                "timestamp": time.time(),
            }
        )

    def finalize(
        self,
        result: str,
        confidence: float,
    ) -> None:
        """세션을 완료."""
        self.status = "completed"
        self.final_result = result
        self.final_confidence = confidence

    def get_summary(self) -> dict:
        """세션 요약을 반환."""
        return {
            "session_id": self.session_id,
            "problem_text": self.problem_text,
            "participants": self.participant_ids,
            "status": self.status,
            "contribution_count": len(self.contributions),
            "final_result": self.final_result,
            "final_confidence": self.final_confidence,
        }


# ---------------------------------------------------------------------------
# 사회적 상호작용 관리자 (메인 진입점)
# ---------------------------------------------------------------------------


class SocialInteractionManager:
    """
    사회적 상호작용을 통합 관리하는 매니저.

    에이전트 등록, 메시지 보드, 지식 공유, 소셜 네트워크,
    협업 세션을 하나의 인터페이스로 제공한다.
    """

    def __init__(self) -> None:
        self.message_board = MessageBoard()
        self.knowledge_sharing = KnowledgeSharing()
        self.social_network = SocialNetwork()
        self.collaboration_sessions: dict[str, CollaborationSession] = {}

    def register_agent(
        self,
        agent_id: str,
        name: str,
        specialization: str = "general",
    ) -> None:
        """에이전트를 등록."""
        self.social_network.register_agent(agent_id, name, specialization)

    def send_message(
        self,
        sender_id: str,
        content: str,
        message_type: str = "knowledge_share",
        receiver_id: Optional[str] = None,
        priority: int = 1,
    ) -> str:
        """메시지를 전송."""
        return self.message_board.post(
            sender_id=sender_id,
            content=content,
            message_type=message_type,
            receiver_id=receiver_id,
            priority=priority,
        )

    def get_messages(
        self,
        agent_id: str,
        unread_only: bool = False,
        limit: int = 50,
    ) -> list[dict]:
        """메시지를 조회."""
        msgs = self.message_board.get_messages(agent_id, unread_only=unread_only, limit=limit)
        return [
            {
                "message_id": m.message_id,
                "sender_id": m.sender_id,
                "receiver_id": m.receiver_id,
                "content": m.content,
                "message_type": m.message_type,
                "timestamp": m.timestamp,
                "read": m.read,
                "priority": m.priority,
            }
            for m in msgs
        ]

    def mark_message_read(self, message_id: str, agent_id: str) -> bool:
        """메시지를 읽음으로 표시."""
        return self.message_board.mark_read(message_id, agent_id)

    def share_knowledge(
        self,
        sender_id: str,
        var_name: str,
        value: str,
        confidence: float,
        source_text: str,
        lang: str = "ko",
    ) -> str:
        """지식을 공유."""
        return self.knowledge_sharing.share_pattern(
            sender_id=sender_id,
            var_name=var_name,
            value=value,
            confidence=confidence,
            source_text=source_text,
            lang=lang,
        )

    def get_shared_knowledge(
        self,
        var_name: str,
        min_confidence: float = 0.5,
        exclude_sender: Optional[str] = None,
    ) -> list[dict]:
        """공유된 지식을 조회."""
        return self.knowledge_sharing.get_shared_patterns(
            var_name=var_name,
            min_confidence=min_confidence,
            exclude_sender=exclude_sender,
        )

    def merge_shared_knowledge(
        self,
        receiver_id: str,
        var_name: str,
        value: str,
        confidence: float,
        source_text: str,
        lang: str = "ko",
    ) -> dict:
        """공유된 지식을 자신의 지식 베이스에 병합."""
        return self.knowledge_sharing.merge_pattern(
            receiver_id=receiver_id,
            var_name=var_name,
            value=value,
            confidence=confidence,
            source_text=source_text,
            lang=lang,
        )

    def set_trust(
        self,
        from_agent: str,
        to_agent: str,
        trust_value: float,
    ) -> None:
        """에이전트 간 신뢰도를 설정."""
        self.social_network.set_trust(from_agent, to_agent, trust_value)

    def get_trust(
        self,
        from_agent: str,
        to_agent: str,
    ) -> float:
        """에이전트 간 신뢰도를 조회."""
        return self.social_network.get_trust(from_agent, to_agent)

    def record_interaction(
        self,
        agent_a: str,
        agent_b: str,
        success: bool = True,
    ) -> None:
        """두 에이전트 간의 상호 작용을 기록."""
        self.social_network.record_interaction(agent_a, agent_b, success)

    def start_collaboration(
        self,
        problem_text: str,
        participant_ids: list[str],
    ) -> str:
        """협업 세션을 시작."""
        session_id = f"collab_{uuid.uuid4().hex[:8]}"
        session = CollaborationSession(
            session_id=session_id,
            problem_text=problem_text,
            participant_ids=participant_ids,
        )
        self.collaboration_sessions[session_id] = session
        return session_id

    def add_collaboration_contribution(
        self,
        session_id: str,
        agent_id: str,
        contribution_type: str,
        content: str,
        confidence: float,
    ) -> bool:
        """협업 세션에 기여를 추가."""
        session = self.collaboration_sessions.get(session_id)
        if session is None:
            return False
        session.add_contribution(agent_id, contribution_type, content, confidence)
        return True

    def finalize_collaboration(
        self,
        session_id: str,
        result: str,
        confidence: float,
    ) -> bool:
        """협업 세션을 완료."""
        session = self.collaboration_sessions.get(session_id)
        if session is None:
            return False
        session.finalize(result, confidence)
        return True

    def get_stats(self) -> dict:
        """전체 사회적 상호작용 통계를 반환."""
        return {
            "message_board": {
                "total_messages": len(self.message_board.messages),
                "unread_total": sum(self.message_board.unread_count.values()),
            },
            "knowledge_sharing": self.knowledge_sharing.get_stats(),
            "social_network": self.social_network.get_stats(),
            "collaboration_sessions": len(self.collaboration_sessions),
            "active_sessions": sum(
                1 for s in self.collaboration_sessions.values()
                if s.status == "active"
            ),
        }


# ---------------------------------------------------------------------------
# 전역 사회적 상호작용 관리자 (싱글톤)
# ---------------------------------------------------------------------------

_global_social_manager: Optional[SocialInteractionManager] = None


def get_global_social_manager() -> SocialInteractionManager:
    """전역 사회적 상호작용 관리자 인스턴스를 반환 (싱글톤)."""
    global _global_social_manager
    if _global_social_manager is None:
        _global_social_manager = SocialInteractionManager()
    return _global_social_manager