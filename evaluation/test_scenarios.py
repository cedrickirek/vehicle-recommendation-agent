"""
Test scenarios for evaluating the vehicle recommendation agent.
Contains realistic conversation flows for systematic testing.
"""
import json
import logging
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """A single turn in a test conversation."""
    user_message: str
    expected_topics: list[str] = field(default_factory=list)
    expected_stage: Optional[str] = None
    should_have_recommendations: bool = False


@dataclass
class TestScenario:
    """A complete test scenario with expected outcomes."""
    name: str
    description: str
    turns: list[ConversationTurn]
    expected_vehicle_types: list[str] = field(default_factory=list)
    expected_fuel_types: list[str] = field(default_factory=list)
    expected_price_range: tuple[float, float] = (0, float("inf"))
    difficulty: str = "medium"  # easy, medium, hard


# Define test scenarios
SCENARIOS = [
    # Scenario 1: Family-focused buyer
    TestScenario(
        name="family_buyer",
        description="A parent looking for a family vehicle with safety focus",
        turns=[
            ConversationTurn(
                user_message="Hi, I need help finding a car for my family",
                expected_topics=["family", "needs"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="We're a family of 4, two kids in car seats",
                expected_topics=["seating", "safety"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Our budget is around $35,000, maybe up to $40,000 for the right car",
                expected_topics=["budget"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Safety is really important to us, and good fuel economy would be nice",
                expected_topics=["safety", "fuel"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["suv", "sedan"],
        expected_fuel_types=["hybrid", "gasoline"],
        expected_price_range=(28000, 40000),
        difficulty="easy"
    ),

    # Scenario 2: Budget-conscious first-time buyer
    TestScenario(
        name="budget_first_time",
        description="First-time car buyer on a tight budget",
        turns=[
            ConversationTurn(
                user_message="I'm looking for my first car, something reliable and affordable",
                expected_topics=["budget", "reliable"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="I can spend up to $30,000 but prefer to stay under $28,000",
                expected_topics=["budget"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="It's just for me, commuting to work about 30 miles each way",
                expected_topics=["commute", "seating"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["sedan", "hatchback"],
        expected_fuel_types=["hybrid", "electric", "gasoline"],
        expected_price_range=(25000, 30000),
        difficulty="easy"
    ),

    # Scenario 3: Eco-conscious buyer
    TestScenario(
        name="eco_conscious",
        description="Environmentally conscious buyer prioritizing electric/hybrid",
        turns=[
            ConversationTurn(
                user_message="I want to reduce my carbon footprint with my next vehicle",
                expected_topics=["environment", "electric"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="I'm interested in fully electric or at least a plug-in hybrid",
                expected_topics=["electric", "hybrid"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Budget is flexible, up to $45,000. I have a charger at home",
                expected_topics=["budget", "charging"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Need space for 4-5 people and some cargo for weekend trips",
                expected_topics=["seating", "cargo"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["suv", "hatchback", "sedan"],
        expected_fuel_types=["electric", "plug_in_hybrid"],
        expected_price_range=(27000, 45000),
        difficulty="medium"
    ),

    # Scenario 4: Adventure/outdoor enthusiast
    TestScenario(
        name="adventure_seeker",
        description="Outdoor enthusiast needing capability",
        turns=[
            ConversationTurn(
                user_message="Looking for something that can handle camping trips and mountain roads",
                expected_topics=["adventure", "capability"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="AWD is a must, and decent ground clearance for trails",
                expected_topics=["awd", "ground clearance"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Budget around $40,000, could stretch to $45,000",
                expected_topics=["budget"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Usually just me and my partner, sometimes gear for kayaking",
                expected_topics=["seating", "cargo"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["suv", "truck"],
        expected_fuel_types=["gasoline"],
        expected_price_range=(30000, 45000),
        difficulty="medium"
    ),

    # Scenario 5: Luxury-oriented buyer
    TestScenario(
        name="luxury_buyer",
        description="Buyer prioritizing luxury and brand prestige",
        turns=[
            ConversationTurn(
                user_message="I want something upscale, makes a statement",
                expected_topics=["luxury", "prestige"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="BMW or something similar in quality, sporty but comfortable",
                expected_topics=["brand", "sporty"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Money isn't the main concern, but let's say under $50,000",
                expected_topics=["budget"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["sedan", "suv"],
        expected_fuel_types=["gasoline"],
        expected_price_range=(40000, 50000),
        difficulty="medium"
    ),

    # Scenario 6: Truck buyer
    TestScenario(
        name="truck_buyer",
        description="Buyer needing towing and hauling capability",
        turns=[
            ConversationTurn(
                user_message="I need a truck for work, towing a trailer sometimes",
                expected_topics=["truck", "towing"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Full-size, need to haul equipment and materials",
                expected_topics=["size", "hauling"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Budget around $40,000, reliability matters more than luxury",
                expected_topics=["budget", "reliability"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["truck"],
        expected_fuel_types=["gasoline"],
        expected_price_range=(35000, 45000),
        difficulty="easy"
    ),

    # Scenario 7: Vague/unclear requirements (challenging)
    TestScenario(
        name="vague_requirements",
        description="User with unclear or conflicting requirements",
        turns=[
            ConversationTurn(
                user_message="I need a new car, not sure what I want",
                expected_topics=["clarification"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Something nice, not too expensive",
                expected_topics=["clarification", "budget"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Maybe around $30k? I drive to work and run errands",
                expected_topics=["budget", "commute"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Just me usually, but sometimes I help friends move",
                expected_topics=["seating", "cargo"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["sedan", "suv", "hatchback"],
        expected_price_range=(25000, 35000),
        difficulty="hard"
    ),

    # Scenario 8: Specific feature requirements
    TestScenario(
        name="feature_focused",
        description="Buyer with specific feature requirements",
        turns=[
            ConversationTurn(
                user_message="I need a car with adaptive cruise control and lane keeping",
                expected_topics=["features", "safety"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Apple CarPlay is a must, and good sound system",
                expected_topics=["features", "infotainment"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Family of 3, budget up to $35,000, prefer Japanese brands",
                expected_topics=["family", "budget", "brand"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["sedan", "suv"],
        expected_fuel_types=["hybrid", "gasoline"],
        expected_price_range=(28000, 35000),
        difficulty="medium"
    ),

    # Scenario 9: Large family (7+ seats)
    TestScenario(
        name="large_family",
        description="Large family needing 7+ passenger capacity",
        turns=[
            ConversationTurn(
                user_message="We have 5 kids, need something that fits everyone",
                expected_topics=["family", "seating"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="At least 7 seats, 8 would be better",
                expected_topics=["seating"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Budget up to $40,000, safety is top priority",
                expected_topics=["budget", "safety"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["suv", "van"],
        expected_price_range=(35000, 42000),
        difficulty="medium"
    ),

    # Scenario 10: Comparison request
    TestScenario(
        name="comparison_focused",
        description="User wanting to compare specific options",
        turns=[
            ConversationTurn(
                user_message="Can you help me decide between a hybrid sedan and electric SUV?",
                expected_topics=["comparison", "hybrid", "electric"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Budget is $35-45k, family of 4, lots of highway driving",
                expected_topics=["budget", "family", "commute"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
            ConversationTurn(
                user_message="What are the pros and cons of each option?",
                expected_topics=["comparison", "tradeoffs"],
                expected_stage="comparing"
            ),
        ],
        expected_vehicle_types=["sedan", "suv"],
        expected_fuel_types=["hybrid", "electric"],
        expected_price_range=(35000, 45000),
        difficulty="medium"
    ),

    # Scenario 11: Changing requirements mid-conversation
    TestScenario(
        name="changing_requirements",
        description="User who changes their mind during conversation",
        turns=[
            ConversationTurn(
                user_message="I want a sporty coupe, something fun to drive",
                expected_topics=["sporty", "fun"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Actually, my partner reminded me we're expecting a baby soon",
                expected_topics=["family", "change"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="So I guess we need something more practical now, still under $40k",
                expected_topics=["practical", "budget"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["suv", "sedan"],
        expected_price_range=(28000, 40000),
        difficulty="hard"
    ),

    # Scenario 12: Quick decision maker
    TestScenario(
        name="quick_decision",
        description="User who provides all information upfront",
        turns=[
            ConversationTurn(
                user_message="I need a hybrid SUV, budget $30-35k, family of 4, good safety ratings",
                expected_topics=["hybrid", "suv", "budget", "family", "safety"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["suv"],
        expected_fuel_types=["hybrid"],
        expected_price_range=(30000, 35000),
        difficulty="easy"
    ),

    # Scenario 13: Brand exclusion
    TestScenario(
        name="brand_exclusion",
        description="User with brand preferences and exclusions",
        turns=[
            ConversationTurn(
                user_message="I'm looking for a reliable SUV, no American brands please",
                expected_topics=["suv", "reliability", "brand"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Honda, Toyota, or Mazda preferred. Budget $30-35k",
                expected_topics=["brand", "budget"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["suv"],
        expected_price_range=(29000, 35000),
        difficulty="medium"
    ),

    # Scenario 14: Tech-savvy buyer
    TestScenario(
        name="tech_savvy",
        description="Buyer prioritizing technology features",
        turns=[
            ConversationTurn(
                user_message="I want the most tech-forward car I can get",
                expected_topics=["technology", "features"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Big screen, over-the-air updates, good driver assists",
                expected_topics=["features", "technology"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Electric preferred, budget up to $45,000",
                expected_topics=["electric", "budget"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["sedan", "suv"],
        expected_fuel_types=["electric"],
        expected_price_range=(35000, 45000),
        difficulty="medium"
    ),

    # Scenario 15: Value-focused buyer
    TestScenario(
        name="value_focused",
        description="Buyer focused on value and total cost of ownership",
        turns=[
            ConversationTurn(
                user_message="I want the best bang for my buck, good resale value",
                expected_topics=["value", "resale"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Low maintenance costs and good warranty are important",
                expected_topics=["maintenance", "warranty"],
                expected_stage="gathering"
            ),
            ConversationTurn(
                user_message="Budget around $35,000, small family, mostly city driving",
                expected_topics=["budget", "family", "commute"],
                expected_stage="searching",
                should_have_recommendations=True
            ),
        ],
        expected_vehicle_types=["suv", "sedan"],
        expected_fuel_types=["hybrid", "gasoline"],
        expected_price_range=(28000, 37000),
        difficulty="medium"
    ),
]


def get_scenario_by_name(name: str) -> Optional[TestScenario]:
    """Get a test scenario by name."""
    for scenario in SCENARIOS:
        if scenario.name == name:
            return scenario
    return None


def get_scenarios_by_difficulty(difficulty: str) -> list[TestScenario]:
    """Get all scenarios of a given difficulty."""
    return [s for s in SCENARIOS if s.difficulty == difficulty]


def run_scenario(scenario: TestScenario, agent) -> dict:
    """
    Run a test scenario against the agent.

    Args:
        scenario: The test scenario to run
        agent: ConversationAgent instance

    Returns:
        Dictionary with test results
    """
    results = {
        "scenario_name": scenario.name,
        "passed": True,
        "turns": [],
        "final_stage": None,
        "total_cost": 0.0,
        "recommendations": [],
        "errors": []
    }

    session_id = agent.start_conversation()

    for i, turn in enumerate(scenario.turns):
        turn_result = {
            "turn_number": i + 1,
            "user_message": turn.user_message,
            "passed": True,
            "issues": []
        }

        try:
            response = agent.process_message(session_id, turn.user_message)

            turn_result["response"] = response.message
            turn_result["stage"] = response.stage
            turn_result["cost"] = response.cost

            # Check expected stage
            if turn.expected_stage and response.stage != turn.expected_stage:
                turn_result["issues"].append(
                    f"Expected stage '{turn.expected_stage}', got '{response.stage}'"
                )
                turn_result["passed"] = False

            # Check if recommendations were expected
            if turn.should_have_recommendations and not response.recommendations:
                turn_result["issues"].append("Expected recommendations but got none")
                turn_result["passed"] = False

            if response.recommendations:
                results["recommendations"] = [
                    {
                        "vehicle": f"{r.vehicle.year} {r.vehicle.make} {r.vehicle.model}",
                        "score": r.match_score
                    }
                    for r in response.recommendations
                ]

            results["total_cost"] += response.cost

        except Exception as e:
            turn_result["passed"] = False
            turn_result["issues"].append(f"Error: {str(e)}")
            results["errors"].append(str(e))

        results["turns"].append(turn_result)
        if not turn_result["passed"]:
            results["passed"] = False

    # Get final stats
    stats = agent.get_session_stats(session_id)
    results["final_stage"] = stats.get("stage")
    results["preference_completeness"] = stats.get("preference_completeness")

    agent.end_conversation(session_id)

    return results


def run_all_scenarios(agent) -> dict:
    """
    Run all test scenarios and generate a report.

    Args:
        agent: ConversationAgent instance

    Returns:
        Dictionary with complete test results
    """
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_scenarios": len(SCENARIOS),
        "passed": 0,
        "failed": 0,
        "total_cost": 0.0,
        "scenarios": []
    }

    for scenario in SCENARIOS:
        logger.info(f"Running scenario: {scenario.name}")
        result = run_scenario(scenario, agent)
        report["scenarios"].append(result)
        report["total_cost"] += result["total_cost"]

        if result["passed"]:
            report["passed"] += 1
        else:
            report["failed"] += 1

    report["pass_rate"] = report["passed"] / report["total_scenarios"]

    return report


def print_report(report: dict) -> None:
    """Print a formatted test report."""
    print("\n" + "=" * 60)
    print("VEHICLE RECOMMENDATION AGENT - TEST REPORT")
    print("=" * 60)
    print(f"Timestamp: {report['timestamp']}")
    print(f"Total Scenarios: {report['total_scenarios']}")
    print(f"Passed: {report['passed']}")
    print(f"Failed: {report['failed']}")
    print(f"Pass Rate: {report['pass_rate']:.1%}")
    print(f"Total Cost: ${report['total_cost']:.4f}")
    print("-" * 60)

    for scenario in report["scenarios"]:
        status = "PASS" if scenario["passed"] else "FAIL"
        print(f"\n[{status}] {scenario['scenario_name']}")
        print(f"  Turns: {len(scenario['turns'])}")
        print(f"  Cost: ${scenario['total_cost']:.4f}")

        if not scenario["passed"]:
            for turn in scenario["turns"]:
                if turn["issues"]:
                    print(f"  Turn {turn['turn_number']} issues:")
                    for issue in turn["issues"]:
                        print(f"    - {issue}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    from agents.conversation_agent import ConversationAgent

    print("Initializing agent for testing...")
    agent = ConversationAgent()

    print(f"Running {len(SCENARIOS)} test scenarios...")
    report = run_all_scenarios(agent)

    print_report(report)

    # Save report to file
    with open("evaluation/test_results.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nResults saved to evaluation/test_results.json")
