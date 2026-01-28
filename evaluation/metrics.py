"""
Evaluation metrics for the vehicle recommendation agent.
Measures conversation quality, recommendation relevance, and efficiency.
"""
import json
import logging
import argparse
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ConversationMetrics:
    """Metrics for a single conversation."""
    session_id: str
    turn_count: int = 0
    total_cost: float = 0.0
    preference_completeness: float = 0.0
    recommendation_count: int = 0
    avg_match_score: float = 0.0
    reached_recommendations: bool = False
    clarification_count: int = 0
    stage_transitions: list[str] = field(default_factory=list)


@dataclass
class AggregateMetrics:
    """Aggregate metrics across multiple conversations."""
    total_conversations: int = 0
    avg_turns_to_recommendation: float = 0.0
    avg_cost_per_conversation: float = 0.0
    avg_preference_completeness: float = 0.0
    avg_match_score: float = 0.0
    recommendation_rate: float = 0.0
    avg_clarifications: float = 0.0


class MetricsCollector:
    """Collects and computes evaluation metrics."""

    def __init__(self):
        self.conversations: list[ConversationMetrics] = []

    def record_conversation(
        self,
        session_id: str,
        turn_count: int,
        total_cost: float,
        preference_completeness: float,
        recommendations: list[dict],
        clarification_count: int,
        stage_transitions: list[str]
    ) -> ConversationMetrics:
        """Record metrics for a completed conversation."""
        metrics = ConversationMetrics(
            session_id=session_id,
            turn_count=turn_count,
            total_cost=total_cost,
            preference_completeness=preference_completeness,
            recommendation_count=len(recommendations),
            avg_match_score=sum(r.get("match_score", 0) for r in recommendations) / max(len(recommendations), 1),
            reached_recommendations=len(recommendations) > 0,
            clarification_count=clarification_count,
            stage_transitions=stage_transitions
        )
        self.conversations.append(metrics)
        return metrics

    def compute_aggregate_metrics(self) -> AggregateMetrics:
        """Compute aggregate metrics across all recorded conversations."""
        if not self.conversations:
            return AggregateMetrics()

        n = len(self.conversations)
        successful = [c for c in self.conversations if c.reached_recommendations]

        return AggregateMetrics(
            total_conversations=n,
            avg_turns_to_recommendation=sum(c.turn_count for c in successful) / max(len(successful), 1),
            avg_cost_per_conversation=sum(c.total_cost for c in self.conversations) / n,
            avg_preference_completeness=sum(c.preference_completeness for c in self.conversations) / n,
            avg_match_score=sum(c.avg_match_score for c in successful) / max(len(successful), 1),
            recommendation_rate=len(successful) / n,
            avg_clarifications=sum(c.clarification_count for c in self.conversations) / n
        )

    def to_dict(self) -> dict:
        """Convert metrics to dictionary."""
        aggregate = self.compute_aggregate_metrics()
        return {
            "aggregate": {
                "total_conversations": aggregate.total_conversations,
                "avg_turns_to_recommendation": aggregate.avg_turns_to_recommendation,
                "avg_cost_per_conversation": aggregate.avg_cost_per_conversation,
                "avg_preference_completeness": aggregate.avg_preference_completeness,
                "avg_match_score": aggregate.avg_match_score,
                "recommendation_rate": aggregate.recommendation_rate,
                "avg_clarifications": aggregate.avg_clarifications
            },
            "conversations": [
                {
                    "session_id": c.session_id,
                    "turn_count": c.turn_count,
                    "total_cost": c.total_cost,
                    "preference_completeness": c.preference_completeness,
                    "recommendation_count": c.recommendation_count,
                    "avg_match_score": c.avg_match_score,
                    "reached_recommendations": c.reached_recommendations
                }
                for c in self.conversations
            ]
        }


def compute_relevance_score(
    recommendations: list[dict],
    expected_vehicle_types: list[str],
    expected_fuel_types: list[str],
    expected_price_range: tuple[float, float]
) -> float:
    """
    Compute relevance score based on how well recommendations match expectations.

    Args:
        recommendations: List of recommendation dicts with vehicle info
        expected_vehicle_types: Expected vehicle types
        expected_fuel_types: Expected fuel types
        expected_price_range: Expected (min, max) price range

    Returns:
        Relevance score from 0.0 to 1.0
    """
    if not recommendations:
        return 0.0

    scores = []

    for rec in recommendations:
        score = 0.0
        checks = 0

        # Vehicle type match
        if expected_vehicle_types:
            vehicle_type = rec.get("vehicle_type", "")
            if vehicle_type in expected_vehicle_types:
                score += 1.0
            checks += 1

        # Fuel type match
        if expected_fuel_types:
            fuel_type = rec.get("fuel_type", "")
            if fuel_type in expected_fuel_types:
                score += 1.0
            checks += 1

        # Price range match
        price = rec.get("price", 0)
        min_price, max_price = expected_price_range
        if min_price <= price <= max_price:
            score += 1.0
        elif price < min_price * 0.9 or price > max_price * 1.1:
            score += 0.0  # Outside range with buffer
        else:
            score += 0.5  # Within buffer
        checks += 1

        if checks > 0:
            scores.append(score / checks)

    return sum(scores) / len(scores) if scores else 0.0


def compute_efficiency_score(
    turn_count: int,
    reached_recommendations: bool,
    max_turns: int = 8
) -> float:
    """
    Compute conversation efficiency score.

    Args:
        turn_count: Number of conversation turns
        reached_recommendations: Whether recommendations were provided
        max_turns: Maximum expected turns

    Returns:
        Efficiency score from 0.0 to 1.0
    """
    if not reached_recommendations:
        return 0.0

    # Fewer turns = more efficient
    efficiency = max(0, 1.0 - (turn_count - 1) / max_turns)
    return efficiency


def compute_satisfaction_proxy(
    clarification_count: int,
    preference_completeness: float,
    avg_match_score: float
) -> float:
    """
    Compute a proxy for user satisfaction.

    This combines multiple factors that typically correlate with satisfaction:
    - Fewer clarifications needed
    - Higher preference understanding
    - Better recommendation matches

    Args:
        clarification_count: Number of clarification questions asked
        preference_completeness: How complete the preference profile is (0-1)
        avg_match_score: Average match score of recommendations (0-1)

    Returns:
        Satisfaction proxy score from 0.0 to 1.0
    """
    # Penalize too many clarifications (0-3 is good, 4+ reduces score)
    clarification_penalty = min(clarification_count, 4) / 4 * 0.2

    # Weight the components
    score = (
        preference_completeness * 0.3 +
        avg_match_score * 0.5 +
        (1.0 - clarification_penalty) * 0.2
    )

    return min(1.0, max(0.0, score))


def generate_report(metrics_file: Optional[str] = None) -> dict:
    """
    Generate a metrics report from test results.

    Args:
        metrics_file: Path to JSON file with test results

    Returns:
        Dictionary with computed metrics
    """
    if metrics_file is None:
        metrics_file = Path(__file__).parent / "test_results.json"

    try:
        with open(metrics_file, "r") as f:
            test_results = json.load(f)
    except FileNotFoundError:
        logger.error(f"Metrics file not found: {metrics_file}")
        return {}

    collector = MetricsCollector()

    for scenario in test_results.get("scenarios", []):
        # Extract metrics from scenario results
        recommendations = scenario.get("recommendations", [])

        # Count clarifications (turns where clarification was needed)
        clarification_count = sum(
            1 for turn in scenario.get("turns", [])
            if "clarification" in str(turn.get("response", "")).lower()
        )

        collector.record_conversation(
            session_id=scenario["scenario_name"],
            turn_count=len(scenario.get("turns", [])),
            total_cost=scenario.get("total_cost", 0.0),
            preference_completeness=scenario.get("preference_completeness", 0.0),
            recommendations=recommendations,
            clarification_count=clarification_count,
            stage_transitions=[t.get("stage", "") for t in scenario.get("turns", [])]
        )

    report = {
        "timestamp": datetime.now().isoformat(),
        "source_file": str(metrics_file),
        "metrics": collector.to_dict(),
        "summary": {
            "total_scenarios": test_results.get("total_scenarios", 0),
            "pass_rate": test_results.get("pass_rate", 0.0),
            "total_cost": test_results.get("total_cost", 0.0)
        }
    }

    return report


def print_metrics_report(report: dict) -> None:
    """Print formatted metrics report."""
    print("\n" + "=" * 60)
    print("EVALUATION METRICS REPORT")
    print("=" * 60)
    print(f"Timestamp: {report.get('timestamp', 'N/A')}")
    print(f"Source: {report.get('source_file', 'N/A')}")

    metrics = report.get("metrics", {}).get("aggregate", {})
    print("\n--- Aggregate Metrics ---")
    print(f"Total Conversations: {metrics.get('total_conversations', 0)}")
    print(f"Avg Turns to Recommendation: {metrics.get('avg_turns_to_recommendation', 0):.2f}")
    print(f"Avg Cost per Conversation: ${metrics.get('avg_cost_per_conversation', 0):.4f}")
    print(f"Avg Preference Completeness: {metrics.get('avg_preference_completeness', 0):.1%}")
    print(f"Avg Match Score: {metrics.get('avg_match_score', 0):.1%}")
    print(f"Recommendation Rate: {metrics.get('recommendation_rate', 0):.1%}")
    print(f"Avg Clarifications: {metrics.get('avg_clarifications', 0):.2f}")

    summary = report.get("summary", {})
    print("\n--- Test Summary ---")
    print(f"Total Scenarios: {summary.get('total_scenarios', 0)}")
    print(f"Pass Rate: {summary.get('pass_rate', 0):.1%}")
    print(f"Total Cost: ${summary.get('total_cost', 0):.4f}")

    print("\n" + "=" * 60)


def main():
    """Main function for CLI usage."""
    parser = argparse.ArgumentParser(description="Evaluation Metrics for Vehicle Recommendation Agent")
    parser.add_argument(
        "--report",
        action="store_true",
        help="Generate and display metrics report"
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to test results JSON file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save metrics report"
    )

    args = parser.parse_args()

    if args.report:
        report = generate_report(args.file)
        if report:
            print_metrics_report(report)

            if args.output:
                with open(args.output, "w") as f:
                    json.dump(report, f, indent=2)
                print(f"\nReport saved to {args.output}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
