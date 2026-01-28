"""
Integration tests for the FastAPI endpoints.
"""
import pytest
from unittest.mock import Mock, patch, AsyncMock
from fastapi.testclient import TestClient

# We'll mock the agent before importing the app
with patch('api.fastapi_app.ConversationAgent') as MockAgent:
    mock_agent = Mock()
    mock_agent.vehicle_matcher.inventory = []
    MockAgent.return_value = mock_agent
    from api.fastapi_app import app


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


@pytest.fixture
def mock_agent_instance():
    """Create a mock agent for testing."""
    from api import fastapi_app

    mock = Mock()
    mock.vehicle_matcher = Mock()
    mock.vehicle_matcher.inventory = [
        Mock(
            id="v001",
            make="Toyota",
            model="Camry",
            year=2024,
            price=28000,
            fuel_type="hybrid",
            vehicle_type="sedan",
            seating_capacity=5,
            safety_rating=5.0,
            reliability_rating=4.8
        )
    ]
    mock.vehicle_matcher.get_inventory_stats.return_value = {
        "total": 1,
        "price_range": {"min": 28000, "max": 28000},
        "fuel_types": {"hybrid": 1},
        "vehicle_types": {"sedan": 1}
    }
    mock.llm = Mock()
    mock.llm.get_stats.return_value = {
        "total_cost": 0.05,
        "request_count": 5,
        "token_usage": {"input": 500, "output": 200}
    }

    fastapi_app.agent = mock
    return mock


class TestHealthEndpoint:
    """Tests for health check endpoint."""

    def test_health_check(self, client, mock_agent_instance):
        """Test health check returns healthy status."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["agent_ready"] is True


class TestConversationEndpoints:
    """Tests for conversation endpoints."""

    def test_start_conversation(self, client, mock_agent_instance):
        """Test starting a new conversation."""
        mock_agent_instance.start_conversation.return_value = "test-session-123"

        response = client.post("/conversation/start")
        assert response.status_code == 200
        data = response.json()
        assert "session_id" in data
        assert data["session_id"] == "test-session-123"

    def test_send_message(self, client, mock_agent_instance):
        """Test sending a message."""
        from data.models import AgentResponse

        mock_agent_instance.get_session.return_value = Mock(session_id="test-123")
        mock_agent_instance.process_message.return_value = AgentResponse(
            message="Hello! How can I help you?",
            recommendations=[],
            requires_clarification=False,
            clarification_questions=[],
            stage="gathering",
            confidence=0.5,
            cost=0.01
        )

        response = client.post("/conversation/message", json={
            "session_id": "test-123",
            "message": "Hello"
        })

        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert data["stage"] == "gathering"

    def test_send_message_session_not_found(self, client, mock_agent_instance):
        """Test sending message to nonexistent session."""
        mock_agent_instance.get_session.return_value = None

        response = client.post("/conversation/message", json={
            "session_id": "nonexistent",
            "message": "Hello"
        })

        assert response.status_code == 404

    def test_get_recommendations(self, client, mock_agent_instance):
        """Test getting recommendations."""
        from data.models import Vehicle, VehicleRecommendation, FuelType, VehicleType

        vehicle = Vehicle(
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
            reliability_rating=4.8,
            features=["Adaptive Cruise"]
        )

        mock_agent_instance.get_session.return_value = Mock(session_id="test-123")
        mock_agent_instance.get_recommendations.return_value = [
            VehicleRecommendation(
                vehicle=vehicle,
                match_score=0.9,
                reasoning="Great match",
                pros_for_user=["Good value"],
                cons_for_user=[]
            )
        ]

        response = client.get("/conversation/test-123/recommendations")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["vehicle_id"] == "v001"

    def test_compare_vehicles(self, client, mock_agent_instance):
        """Test vehicle comparison."""
        mock_agent_instance.get_session.return_value = Mock(session_id="test-123")
        mock_agent_instance.compare_vehicles.return_value = "The Camry offers better fuel economy..."

        response = client.post("/conversation/compare", json={
            "session_id": "test-123",
            "vehicle_ids": ["v001", "v002"]
        })

        assert response.status_code == 200
        data = response.json()
        assert "comparison" in data
        assert "vehicles_compared" in data

    def test_get_session_stats(self, client, mock_agent_instance):
        """Test getting session statistics."""
        mock_agent_instance.get_session_stats.return_value = {
            "session_id": "test-123",
            "turn_count": 5,
            "stage": "comparing",
            "total_cost": 0.05,
            "preference_completeness": 0.8,
            "num_recommendations": 3,
            "preferences": {"budget_max": 35000}
        }

        response = client.get("/conversation/test-123/stats")

        assert response.status_code == 200
        data = response.json()
        assert data["turn_count"] == 5
        assert data["stage"] == "comparing"

    def test_end_conversation(self, client, mock_agent_instance):
        """Test ending a conversation."""
        mock_agent_instance.end_conversation.return_value = {
            "session_id": "test-123",
            "turn_count": 5,
            "stage": "finalizing",
            "total_cost": 0.05,
            "preference_completeness": 0.8,
            "num_recommendations": 3,
            "preferences": {}
        }

        response = client.delete("/conversation/test-123")

        assert response.status_code == 200
        mock_agent_instance.end_conversation.assert_called_once_with("test-123")


class TestInventoryEndpoints:
    """Tests for inventory endpoints."""

    def test_get_inventory_stats(self, client, mock_agent_instance):
        """Test getting inventory statistics."""
        response = client.get("/inventory/stats")

        assert response.status_code == 200
        data = response.json()
        assert "total" in data
        assert "price_range" in data
        assert "fuel_types" in data

    def test_list_vehicles(self, client, mock_agent_instance):
        """Test listing vehicles."""
        response = client.get("/inventory/vehicles")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_list_vehicles_with_filters(self, client, mock_agent_instance):
        """Test listing vehicles with filters."""
        response = client.get("/inventory/vehicles?fuel_type=hybrid&max_price=30000")

        assert response.status_code == 200


class TestLLMStatsEndpoint:
    """Tests for LLM statistics endpoint."""

    def test_get_llm_stats(self, client, mock_agent_instance):
        """Test getting LLM usage statistics."""
        response = client.get("/stats/llm")

        assert response.status_code == 200
        data = response.json()
        assert "total_cost" in data
        assert "request_count" in data


class TestValidation:
    """Tests for input validation."""

    def test_message_too_long(self, client, mock_agent_instance):
        """Test that overly long messages are rejected."""
        mock_agent_instance.get_session.return_value = Mock()

        long_message = "x" * 1001
        response = client.post("/conversation/message", json={
            "session_id": "test-123",
            "message": long_message
        })

        assert response.status_code == 422  # Validation error

    def test_empty_message(self, client, mock_agent_instance):
        """Test that empty messages are rejected."""
        response = client.post("/conversation/message", json={
            "session_id": "test-123",
            "message": ""
        })

        assert response.status_code == 422

    def test_compare_requires_multiple_vehicles(self, client, mock_agent_instance):
        """Test that comparison requires at least 2 vehicles."""
        mock_agent_instance.get_session.return_value = Mock()

        response = client.post("/conversation/compare", json={
            "session_id": "test-123",
            "vehicle_ids": ["v001"]  # Only one vehicle
        })

        assert response.status_code == 422


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
