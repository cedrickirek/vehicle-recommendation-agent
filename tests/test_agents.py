"""
Unit tests for the vehicle recommendation agents.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock

from data.models import UserPreferences, Vehicle, FuelType, VehicleType
from agents.preference_extractor import PreferenceExtractor
from agents.vehicle_matcher import VehicleMatcher
from agents.conversation_agent import ConversationAgent


class TestPreferenceExtractor:
    """Tests for PreferenceExtractor."""

    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM provider."""
        llm = Mock()
        llm.generate.return_value = {
            "content": '{"budget_max": 35000, "family_size": 4}',
            "cost": 0.01
        }
        return llm

    @pytest.fixture
    def extractor(self, mock_llm):
        """Create a PreferenceExtractor with mock LLM."""
        return PreferenceExtractor(llm_provider=mock_llm)

    def test_extract_preferences_budget(self, extractor):
        """Test extracting budget from message."""
        current_prefs = UserPreferences()
        updated, cost = extractor.extract_preferences(
            "My budget is around $35,000",
            current_prefs
        )
        assert updated.budget_max == 35000
        assert cost > 0

    def test_extract_preferences_family_size(self, extractor):
        """Test extracting family size from message."""
        current_prefs = UserPreferences()
        updated, cost = extractor.extract_preferences(
            "We're a family of 4",
            current_prefs
        )
        assert updated.family_size == 4

    def test_merge_preferences_lists(self, extractor):
        """Test merging list preferences."""
        current = UserPreferences(preferred_fuel_types=["hybrid"])
        extracted = {"preferred_fuel_types": ["electric"]}

        merged = extractor._merge_preferences(current, extracted)
        assert "hybrid" in merged.preferred_fuel_types
        assert "electric" in merged.preferred_fuel_types

    def test_missing_critical_preferences(self, extractor):
        """Test identifying missing critical preferences."""
        empty_prefs = UserPreferences()
        missing = extractor.get_missing_critical_preferences(empty_prefs)

        assert "budget" in missing
        assert "primary_use" in missing
        assert "seating_needs" in missing

    def test_missing_critical_with_budget(self, extractor):
        """Test that budget is not missing when set."""
        prefs = UserPreferences(budget_max=35000)
        missing = extractor.get_missing_critical_preferences(prefs)

        assert "budget" not in missing

    def test_preference_completeness_empty(self, extractor):
        """Test completeness score for empty preferences."""
        prefs = UserPreferences()
        score = extractor.calculate_preference_completeness(prefs)
        assert score == 0.0

    def test_preference_completeness_partial(self, extractor):
        """Test completeness score for partial preferences."""
        prefs = UserPreferences(
            budget_max=35000,
            family_size=4,
            primary_use="family"
        )
        score = extractor.calculate_preference_completeness(prefs)
        assert 0.4 <= score <= 0.6

    def test_preference_completeness_full(self, extractor):
        """Test completeness score for complete preferences."""
        prefs = UserPreferences(
            budget_max=35000,
            budget_min=25000,
            preferred_vehicle_types=["suv"],
            preferred_fuel_types=["hybrid"],
            family_size=4,
            primary_use="family",
            must_have_features=["safety"],
            preferred_brands=["Toyota"]
        )
        score = extractor.calculate_preference_completeness(prefs)
        assert score >= 0.9


class TestVehicleMatcher:
    """Tests for VehicleMatcher."""

    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM provider."""
        llm = Mock()
        llm.generate.return_value = {
            "content": '''[
                {
                    "vehicle_id": "v001",
                    "match_score": 0.9,
                    "reasoning": "Great match",
                    "pros_for_user": ["Good value"],
                    "cons_for_user": ["None"]
                }
            ]''',
            "cost": 0.02
        }
        return llm

    @pytest.fixture
    def matcher(self, mock_llm):
        """Create a VehicleMatcher with mock LLM."""
        matcher = VehicleMatcher(llm_provider=mock_llm)
        # Add some test vehicles
        matcher.inventory = [
            Vehicle(
                id="v001",
                make="Toyota",
                model="Camry",
                year=2024,
                price=28000,
                fuel_type=FuelType.HYBRID,
                vehicle_type=VehicleType.SEDAN,
                seating_capacity=5,
                horsepower=208,
                transmission="CVT",
                drivetrain="FWD",
                cargo_space_cubic_feet=15.1,
                safety_rating=5.0,
                reliability_rating=4.8
            ),
            Vehicle(
                id="v002",
                make="Honda",
                model="CR-V",
                year=2024,
                price=32000,
                fuel_type=FuelType.GASOLINE,
                vehicle_type=VehicleType.SUV,
                seating_capacity=5,
                horsepower=190,
                transmission="CVT",
                drivetrain="AWD",
                cargo_space_cubic_feet=39.2,
                safety_rating=5.0,
                reliability_rating=4.7
            ),
            Vehicle(
                id="v003",
                make="Tesla",
                model="Model 3",
                year=2024,
                price=42000,
                fuel_type=FuelType.ELECTRIC,
                vehicle_type=VehicleType.SEDAN,
                seating_capacity=5,
                horsepower=283,
                transmission="Single-Speed",
                drivetrain="RWD",
                cargo_space_cubic_feet=23,
                safety_rating=5.0,
                reliability_rating=4.2
            )
        ]
        return matcher

    def test_pre_filter_by_budget(self, matcher):
        """Test filtering by budget."""
        prefs = UserPreferences(budget_max=30000)
        filtered = matcher.pre_filter_vehicles(prefs)

        assert len(filtered) == 1
        assert filtered[0].id == "v001"

    def test_pre_filter_by_fuel_type(self, matcher):
        """Test filtering by fuel type."""
        prefs = UserPreferences(preferred_fuel_types=["electric"])
        filtered = matcher.pre_filter_vehicles(prefs)

        assert len(filtered) == 1
        assert filtered[0].id == "v003"

    def test_pre_filter_by_vehicle_type(self, matcher):
        """Test filtering by vehicle type."""
        prefs = UserPreferences(preferred_vehicle_types=["suv"])
        filtered = matcher.pre_filter_vehicles(prefs)

        assert len(filtered) == 1
        assert filtered[0].id == "v002"

    def test_pre_filter_by_seating(self, matcher):
        """Test filtering by seating capacity."""
        prefs = UserPreferences(min_seating_capacity=5)
        filtered = matcher.pre_filter_vehicles(prefs)

        assert len(filtered) == 3  # All have 5 seats

    def test_pre_filter_excluded_brands(self, matcher):
        """Test filtering excluded brands."""
        prefs = UserPreferences(excluded_brands=["Tesla"])
        filtered = matcher.pre_filter_vehicles(prefs)

        assert len(filtered) == 2
        assert all(v.make != "Tesla" for v in filtered)

    def test_rank_vehicles(self, matcher):
        """Test vehicle ranking."""
        prefs = UserPreferences(budget_max=35000)
        recommendations, cost = matcher.rank_vehicles(prefs)

        assert len(recommendations) >= 1
        assert recommendations[0].vehicle.id == "v001"
        assert recommendations[0].match_score == 0.9

    def test_get_vehicle_by_id(self, matcher):
        """Test getting vehicle by ID."""
        vehicle = matcher.get_vehicle_by_id("v001")
        assert vehicle is not None
        assert vehicle.make == "Toyota"

        missing = matcher.get_vehicle_by_id("nonexistent")
        assert missing is None

    def test_inventory_stats(self, matcher):
        """Test inventory statistics."""
        stats = matcher.get_inventory_stats()

        assert stats["total"] == 3
        assert stats["price_range"]["min"] == 28000
        assert stats["price_range"]["max"] == 42000


class TestConversationAgent:
    """Tests for ConversationAgent."""

    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM provider."""
        llm = Mock()
        # Default response for conversation
        llm.generate.return_value = {
            "content": "Hello! I'd be happy to help you find a vehicle.",
            "cost": 0.01
        }
        return llm

    @pytest.fixture
    def agent(self, mock_llm):
        """Create a ConversationAgent with mocks."""
        with patch('agents.conversation_agent.LLMProvider', return_value=mock_llm):
            with patch('agents.conversation_agent.PreferenceExtractor') as MockExtractor:
                with patch('agents.conversation_agent.VehicleMatcher') as MockMatcher:
                    # Setup mock extractor
                    mock_extractor = Mock()
                    mock_extractor.extract_preferences.return_value = (UserPreferences(), 0.01)
                    mock_extractor.calculate_preference_completeness.return_value = 0.5
                    mock_extractor.get_missing_critical_preferences.return_value = []
                    MockExtractor.return_value = mock_extractor

                    # Setup mock matcher
                    mock_matcher = Mock()
                    mock_matcher.inventory = []
                    mock_matcher.rank_vehicles.return_value = ([], 0.02)
                    MockMatcher.return_value = mock_matcher

                    agent = ConversationAgent()
                    agent.llm = mock_llm
                    agent.preference_extractor = mock_extractor
                    agent.vehicle_matcher = mock_matcher
                    return agent

    def test_start_conversation(self, agent):
        """Test starting a new conversation."""
        session_id = agent.start_conversation()

        assert session_id is not None
        assert session_id in agent.sessions
        assert agent.sessions[session_id].stage == "greeting"

    def test_get_session(self, agent):
        """Test retrieving a session."""
        session_id = agent.start_conversation()
        session = agent.get_session(session_id)

        assert session is not None
        assert session.session_id == session_id

    def test_get_nonexistent_session(self, agent):
        """Test retrieving a nonexistent session."""
        session = agent.get_session("nonexistent")
        assert session is None

    def test_process_message_updates_turn_count(self, agent):
        """Test that processing a message updates turn count."""
        session_id = agent.start_conversation()
        initial_turns = agent.sessions[session_id].turn_count

        agent.process_message(session_id, "Hello")

        assert agent.sessions[session_id].turn_count == initial_turns + 1

    def test_process_message_adds_to_history(self, agent):
        """Test that messages are added to history."""
        session_id = agent.start_conversation()

        agent.process_message(session_id, "Hello")

        session = agent.sessions[session_id]
        assert len(session.messages) >= 2  # User + assistant messages

    def test_stage_transitions(self, agent):
        """Test stage transitions from greeting to gathering."""
        session_id = agent.start_conversation()
        assert agent.sessions[session_id].stage == "greeting"

        agent.process_message(session_id, "Hi")

        assert agent.sessions[session_id].stage == "gathering"

    def test_end_conversation(self, agent):
        """Test ending a conversation."""
        session_id = agent.start_conversation()
        agent.process_message(session_id, "Hello")

        stats = agent.end_conversation(session_id)

        assert stats["session_id"] == session_id
        assert session_id not in agent.sessions

    def test_session_stats(self, agent):
        """Test getting session statistics."""
        session_id = agent.start_conversation()
        agent.process_message(session_id, "Hello")

        stats = agent.get_session_stats(session_id)

        assert "session_id" in stats
        assert "turn_count" in stats
        assert "stage" in stats
        assert "preference_completeness" in stats


class TestUserPreferencesModel:
    """Tests for UserPreferences model."""

    def test_default_values(self):
        """Test default values."""
        prefs = UserPreferences()
        assert prefs.budget_min is None
        assert prefs.budget_max is None
        assert prefs.preferred_fuel_types == []
        assert prefs.min_safety_rating == 0.0

    def test_with_values(self):
        """Test with provided values."""
        prefs = UserPreferences(
            budget_max=35000,
            preferred_fuel_types=["hybrid", "electric"],
            family_size=4
        )
        assert prefs.budget_max == 35000
        assert len(prefs.preferred_fuel_types) == 2
        assert prefs.family_size == 4


class TestVehicleModel:
    """Tests for Vehicle model."""

    def test_vehicle_creation(self):
        """Test creating a vehicle."""
        vehicle = Vehicle(
            id="test001",
            make="Toyota",
            model="Camry",
            year=2024,
            price=28000,
            fuel_type=FuelType.HYBRID,
            vehicle_type=VehicleType.SEDAN,
            seating_capacity=5,
            horsepower=208,
            transmission="CVT",
            drivetrain="FWD",
            cargo_space_cubic_feet=15.1,
            safety_rating=5.0,
            reliability_rating=4.8
        )
        assert vehicle.id == "test001"
        assert vehicle.make == "Toyota"
        assert vehicle.fuel_type == "hybrid"

    def test_vehicle_with_optional_fields(self):
        """Test vehicle with optional fields."""
        vehicle = Vehicle(
            id="test002",
            make="Tesla",
            model="Model 3",
            year=2024,
            price=42000,
            fuel_type=FuelType.ELECTRIC,
            vehicle_type=VehicleType.SEDAN,
            seating_capacity=5,
            horsepower=283,
            transmission="Single-Speed",
            drivetrain="RWD",
            cargo_space_cubic_feet=23,
            safety_rating=5.0,
            reliability_rating=4.2,
            range_miles=272,
            features=["Autopilot", "Premium Audio"]
        )
        assert vehicle.range_miles == 272
        assert len(vehicle.features) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
