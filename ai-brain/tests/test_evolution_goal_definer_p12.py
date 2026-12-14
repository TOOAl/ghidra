"""
Phase 12: Evolution Goal Definer tests.

Tests measurable evolution goals for brain self-improvement.
"""

import tempfile
from pathlib import Path

from brain_engine.self_learning.evolution_goal_definer import (
    DEFAULT_CONFIDENCE_GOAL,
    DEFAULT_MAX_ERROR_RATE,
    DEFAULT_MAX_LATENCY_MS,
    DEFAULT_MIN_PATCH_SUCCESS_RATE,
    EvolutionGoal,
    GoalSet,
    create_evolution_goal_definer,
)

# ---------------------------------------------------------------------------
# EvolutionGoal tests
# ---------------------------------------------------------------------------


def test_goal_creation() -> None:
    """EvolutionGoal is created with correct defaults."""
    g = EvolutionGoal(
        goal_id="test_goal",
        name="Test Goal",
        description="A test goal",
        category="analysis",
        target_value=0.9,
        current_value=0.5,
        unit="confidence",
        direction="higher_is_better",
    )
    assert g.goal_id == "test_goal"
    assert g.achieved is False


def test_goal_update_progress_higher_better() -> None:
    """Goal progress for higher_is_better."""
    g = EvolutionGoal(
        goal_id="g1",
        name="Test",
        description="Test",
        category="analysis",
        target_value=0.9,
        current_value=0.5,
        unit="confidence",
        direction="higher_is_better",
    )
    g.update_progress(0.95)
    assert g.achieved is True
    assert g.current_value == 0.95


def test_goal_update_progress_lower_better() -> None:
    """Goal progress for lower_is_better."""
    g = EvolutionGoal(
        goal_id="g2",
        name="Test",
        description="Test",
        category="performance",
        target_value=100.0,
        current_value=200.0,
        unit="ms",
        direction="lower_is_better",
    )
    g.update_progress(50.0)
    assert g.achieved is True


def test_goal_progress_percent() -> None:
    """Goal progress percent calculation."""
    g = EvolutionGoal(
        goal_id="g3",
        name="Test",
        description="Test",
        category="analysis",
        target_value=100.0,
        current_value=50.0,
        unit="score",
        direction="higher_is_better",
    )
    assert g.progress_percent() == 50.0


def test_goal_to_dict() -> None:
    """EvolutionGoal serializes correctly."""
    g = EvolutionGoal(
        goal_id="g4",
        name="Test",
        description="Test",
        category="analysis",
        target_value=0.9,
        current_value=0.5,
        unit="confidence",
        direction="higher_is_better",
    )
    d = g.to_dict()
    assert d["goal_id"] == "g4"
    assert d["achieved"] is False


# ---------------------------------------------------------------------------
# GoalSet tests
# ---------------------------------------------------------------------------


def test_goal_set_add_and_get() -> None:
    """GoalSet add and get goals."""
    gs = GoalSet()
    g = EvolutionGoal(
        goal_id="gs1",
        name="Test",
        description="Test",
        category="analysis",
        target_value=0.9,
        current_value=0.5,
        unit="confidence",
        direction="higher_is_better",
    )
    gs.add_goal(g)
    assert gs.get_goal("gs1") is g
    assert gs.get_total_count() == 1


def test_goal_set_overall_progress() -> None:
    """GoalSet overall progress calculation."""
    gs = GoalSet()
    g1 = EvolutionGoal(
        goal_id="gs2a",
        name="Test1",
        description="Test",
        category="analysis",
        target_value=100.0,
        current_value=50.0,
        unit="score",
        direction="higher_is_better",
    )
    g2 = EvolutionGoal(
        goal_id="gs2b",
        name="Test2",
        description="Test",
        category="analysis",
        target_value=100.0,
        current_value=100.0,
        unit="score",
        direction="higher_is_better",
    )
    gs.add_goal(g1)
    gs.add_goal(g2)
    assert abs(gs.get_overall_progress() - 75.0) < 0.01


def test_goal_set_to_dict() -> None:
    """GoalSet serializes correctly."""
    gs = GoalSet()
    g = EvolutionGoal(
        goal_id="gs3",
        name="Test",
        description="Test",
        category="analysis",
        target_value=0.9,
        current_value=0.5,
        unit="confidence",
        direction="higher_is_better",
    )
    gs.add_goal(g)
    d = gs.to_dict()
    assert d["total_goals"] == 1
    assert d["achieved_goals"] == 0


# ---------------------------------------------------------------------------
# EvolutionGoalDefiner tests
# ---------------------------------------------------------------------------


def test_definer_creation() -> None:
    """EvolutionGoalDefiner creates default goals."""
    with tempfile.TemporaryDirectory() as td:
        definer = create_evolution_goal_definer(state_dir=Path(td))
        goals = definer.get_all_goals()
        assert len(goals) == 4  # 4 default goals


def test_definer_default_goals() -> None:
    """Default goals have correct IDs."""
    with tempfile.TemporaryDirectory() as td:
        definer = create_evolution_goal_definer(state_dir=Path(td))
        ids = set(definer.get_all_goals().keys())
        assert "analysis_confidence" in ids
        assert "max_latency" in ids
        assert "max_error_rate" in ids
        assert "patch_success_rate" in ids


def test_definer_update_goal_progress() -> None:
    """Updating goal progress works."""
    with tempfile.TemporaryDirectory() as td:
        definer = create_evolution_goal_definer(state_dir=Path(td))
        result = definer.update_goal_progress("analysis_confidence", 0.95)
        assert result is True
        goal = definer.get_goal("analysis_confidence")
        assert goal is not None
        assert goal.achieved is True  # 0.95 >= 0.85 target


def test_definer_check_all_goals() -> None:
    """check_all_goals returns dict."""
    with tempfile.TemporaryDirectory() as td:
        definer = create_evolution_goal_definer(state_dir=Path(td))
        results = definer.check_all_goals()
        assert isinstance(results, dict)
        assert len(results) == 4


def test_definer_are_all_goals_achieved() -> None:
    """are_all_goals_achieved works."""
    with tempfile.TemporaryDirectory() as td:
        definer = create_evolution_goal_definer(state_dir=Path(td))
        assert definer.are_all_goals_achieved() is False


def test_definer_update_from_quality_metrics() -> None:
    """update_from_quality_metrics updates all goals."""
    with tempfile.TemporaryDirectory() as td:
        definer = create_evolution_goal_definer(state_dir=Path(td))
        definer.update_from_quality_metrics(
            avg_confidence=0.9,
            avg_latency_ms=50.0,
            avg_error_rate=0.01,
            patch_success_rate=0.95,
        )
        goal = definer.get_goal("analysis_confidence")
        assert goal is not None
        assert goal.achieved is True  # 0.9 >= 0.85


def test_definer_get_goal_set_dict() -> None:
    """get_goal_set_dict returns valid dict."""
    with tempfile.TemporaryDirectory() as td:
        definer = create_evolution_goal_definer(state_dir=Path(td))
        d = definer.get_goal_set_dict()
        assert "total_goals" in d
        assert d["total_goals"] == 4


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_constants() -> None:
    """Default constants have reasonable values."""
    assert DEFAULT_CONFIDENCE_GOAL == 0.85
    assert DEFAULT_MAX_LATENCY_MS == 100.0
    assert DEFAULT_MAX_ERROR_RATE == 0.05
    assert DEFAULT_MIN_PATCH_SUCCESS_RATE == 0.9
