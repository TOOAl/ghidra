"""
사회적 상호작용 모델링 모듈 (Social Interaction Modeling)

다중 에이전트 간 지식 공유, 메시지 보드, 협업/경쟁 시뮬레이션을 제공한다.

순수 Python 구현, 외부 의존 없음.

BrainState 기반 인스턴스 모듈: 더 이상 전역 싱글톤을 사용하지 않으며,
BrainEngine이 생성한 SocialInteractionManager 인스턴스를 주입받아 사용한다.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from brain_engine.config_loader import ConfigLoader
from brain_engine.state import BrainState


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

    BrainState.social_messages에 메시지를 저장하며,
    BrainState.lock로 보호된다.
    """

    def __init__(self, brain_state: BrainState) -> None:
        self.brain_state = brain_state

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
        self.brain_state.add_social_message(
            {
                "message_id": msg_id,
                "sender_id": sender_id,
                "receiver_id": receiver_id,
                "content": content,
                "message_type": message_type,
                "timestamp": msg.timestamp,
                "read": False,
                "priority": priority,
            }
        )
        return msg_id

    def get_messages(
        self,
        agent_id: str,
        unread_only: bool = False,
        message_type: Optional[str] = None,
        limit: int = 50,
    ) -> list[dict]:
        """에이전트가 수신할 메시지를 조회."""
        with self.brain_state._lock:
            results = []
            for msg in self.brain_state.social_messages:
                # 브로드캐스트(None) 또는 자신에게 온 메시지
                if msg["receiver_id"] is None or msg["receiver_id"] == agent_id:
                    if unread_only and msg["read"]:
                        continue
                    if message_type is not None and msg["message_type"] != message_type:
                        continue
                    results.append(dict(msg))

            # 우선순위 순, 시간 순으로 정렬
            results.sort(key=lambda m: (-m["priority"], m["timestamp"]))
            return results[:limit]

    def mark_read(self, message_id: str, agent_id: str) -> bool:
        """메시지를 읽음으로 표시."""
        with self.brain_state._lock:
            for msg in self.brain_state.social_messages:
                if msg["message_id"] == message_id:
                    if msg["receiver_id"] is not None and msg["receiver_id"] != agent_id:
                        return False
                    if not msg["read"]:
                        msg["read"] = True
                    return True
        return False

    def get_unread_count(self, agent_id: str) -> int:
        """읽지 않은 메시지 수를 반환."""
        with self.brain_state._lock:
            return sum(
                1
                for m in self.brain_state.social_messages
                if (m["receiver_id"] is None or m["receiver_id"] == agent_id)
                and not m["read"]
            )


class KnowledgeSharing:
    """
    에이전트 간 지식 조각 공유 및 병합.

    BrainState.social_shared_patterns에 패턴을 저장하며,
    BrainState.lock로 보호된다.
    """

    def __init__(self, brain_state: BrainState) -> None:
        self.brain_state = brain_state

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
        self.brain_state.add_shared_pattern(var_name, pattern)
        return share_id

    def get_shared_patterns(
        self,
        var_name: str,
        min_confidence: float = 0.5,
        exclude_sender: Optional[str] = None,
    ) -> list[dict]:
        """공유된 패턴을 조회."""
        with self.brain_state._lock:
            patterns = self.brain_state.social_shared_patterns.get(var_name, [])
            results = []
            for p in patterns:
                if p["confidence"] >= min_confidence:
                    if exclude_sender is not None and p["sender_id"] == exclude_sender:
                        continue
                    results.append(dict(p))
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
        with self.brain_state._lock:
            existing = self.brain_state.social_shared_patterns.get(var_name, [])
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
            # 방금 추가된 패턴의 used_by에 receiver 추가
            patterns = self.brain_state.social_shared_patterns.get(var_name, [])
            if patterns:
                patterns[-1]["used_by"].append(receiver_id)

            return {
                "action": "added",
                "share_id": share_id,
                "new_confidence": confidence,
            }

    def get_stats(self) -> dict:
        """공유 통계를 반환."""
        with self.brain_state._lock:
            total_patterns = sum(
                len(v) for v in self.brain_state.social_shared_patterns.values()
            )
            return {
                "total_shared_patterns": total_patterns,
                "vars_shared": len(self.brain_state.social_shared_patterns),
                "total_shares": sum(
                    len(v) for v in self.brain_state.social_shared_patterns.values()
                ),
            }


class SocialNetwork:
    """
    에이전트 간 관계 맵.

    BrainState.social_agents, social_trust_matrix, social_interactions에
    데이터를 저장하며, BrainState.lock로 보호된다.
    """

    def __init__(self, brain_state: BrainState) -> None:
        self.brain_state = brain_state

    def register_agent(
        self,
        agent_id: str,
        name: str,
        specialization: str = "general",
    ) -> None:
        """에이전트를 등록."""
        self.brain_state.register_social_agent(agent_id, name, specialization)

    def set_trust(
        self,
        from_agent: str,
        to_agent: str,
        trust_value: float,
    ) -> None:
        """에이전트 간 신뢰도를 설정."""
        self.brain_state.set_social_trust(from_agent, to_agent, trust_value)

    def get_trust(
        self,
        from_agent: str,
        to_agent: str,
    ) -> float:
        """에이전트 간 신뢰도를 조회."""
        with self.brain_state._lock:
            return self.brain_state.social_trust_matrix.get(from_agent, {}).get(
                to_agent, 0.5
            )

    def record_interaction(
        self,
        agent_a: str,
        agent_b: str,
        success: bool = True,
    ) -> None:
        """두 에이전트 간의 상호 작용을 기록."""
        self.brain_state.record_social_interaction(agent_a, agent_b, success)

    def get_trusted_agents(
        self,
        agent_id: str,
        min_trust: float = 0.6,
    ) -> list[str]:
        """특정 에이전트가 신뢰하는 에이전트 목록을 반환."""
        with self.brain_state._lock:
            trusted = self.brain_state.social_trust_matrix.get(agent_id, {})
            return [
                aid for aid, trust in trusted.items()
                if trust >= min_trust
            ]

    def get_stats(self) -> dict:
        """소셜 네트워크 통계를 반환."""
        with self.brain_state._lock:
            total_trust = 0.0
            count = 0
            for a, trusts in self.brain_state.social_trust_matrix.items():
                for b, t in trusts.items():
                    if a != b:
                        total_trust += t
                        count += 1
            avg_trust = total_trust / max(count, 1)

            return {
                "total_agents": len(self.brain_state.social_agents),
                "avg_trust": round(avg_trust, 3),
                "total_interactions": sum(
                    sum(v.values()) for v in self.brain_state.social_interactions.values()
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

    BrainState를 참조해 모든 사회적 상태를 관리한다.
    전역 싱글톤이 아니므로, 여러 매니저 인스턴스가 독립적으로 동작할 수 있다.
    """

    def __init__(
        self, brain_state: BrainState, config_loader: Optional[ConfigLoader] = None
    ) -> None:
        if config_loader is None:
            raise ValueError(
                "SocialInteractionManager requires a config_loader instance. "
                "Pass config_loader=ConfigLoader(...) or inject it from the model."
            )
        self.brain_state = brain_state
        self.config_loader = config_loader
        self.message_board = MessageBoard(brain_state)
        self.knowledge_sharing = KnowledgeSharing(brain_state)
        self.social_network = SocialNetwork(brain_state)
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
        return self.message_board.get_messages(
            agent_id, unread_only=unread_only, limit=limit
        )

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
                "total_messages": len(self.brain_state.social_messages),
                "unread_total": sum(
                    1 for m in self.brain_state.social_messages if not m["read"]
                ),
            },
            "knowledge_sharing": self.knowledge_sharing.get_stats(),
            "social_network": self.social_network.get_stats(),
            "collaboration_sessions": len(self.collaboration_sessions),
            "active_sessions": sum(
                1 for s in self.collaboration_sessions.values()
                if s.status == "active"
            ),
        }