"""Data module for vehicle recommendation system."""
from .models import (
    Vehicle,
    UserPreferences,
    ConversationMessage,
    ConversationState,
    VehicleRecommendation,
    AgentResponse,
    FuelType,
    VehicleType
)

__all__ = [
    "Vehicle",
    "UserPreferences",
    "ConversationMessage",
    "ConversationState",
    "VehicleRecommendation",
    "AgentResponse",
    "FuelType",
    "VehicleType"
]
