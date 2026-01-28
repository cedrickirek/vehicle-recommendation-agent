"""
Data models for the vehicle recommendation system.
"""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum


class FuelType(str, Enum):
    """Available fuel types."""
    GASOLINE = "gasoline"
    DIESEL = "diesel"
    ELECTRIC = "electric"
    HYBRID = "hybrid"
    PLUG_IN_HYBRID = "plug_in_hybrid"


class VehicleType(str, Enum):
    """Vehicle categories."""
    SEDAN = "sedan"
    SUV = "suv"
    TRUCK = "truck"
    VAN = "van"
    COUPE = "coupe"
    HATCHBACK = "hatchback"
    CONVERTIBLE = "convertible"


class Vehicle(BaseModel):
    """Vehicle model with all relevant attributes."""
    id: str
    make: str
    model: str
    year: int
    price: float
    fuel_type: FuelType
    vehicle_type: VehicleType
    seating_capacity: int
    mpg_city: Optional[float] = None
    mpg_highway: Optional[float] = None
    mpg_combined: Optional[float] = None
    range_miles: Optional[int] = None  # For electric vehicles
    horsepower: int
    transmission: str
    drivetrain: str
    cargo_space_cubic_feet: float
    safety_rating: float = Field(ge=0, le=5)
    reliability_rating: float = Field(ge=0, le=5)
    features: List[str] = []
    pros: List[str] = []
    cons: List[str] = []
    description: str = ""

    class Config:
        use_enum_values = True


class UserPreferences(BaseModel):
    """User preferences extracted from conversation."""
    budget_min: Optional[float] = None
    budget_max: Optional[float] = None
    preferred_fuel_types: List[FuelType] = []
    preferred_vehicle_types: List[VehicleType] = []
    min_seating_capacity: Optional[int] = None
    family_size: Optional[int] = None
    primary_use: Optional[str] = None  # commute, family, adventure, luxury
    priority_features: List[str] = []
    must_have_features: List[str] = []
    deal_breakers: List[str] = []
    preferred_brands: List[str] = []
    excluded_brands: List[str] = []
    min_safety_rating: float = 0.0
    min_reliability_rating: float = 0.0
    max_age_years: Optional[int] = None

    class Config:
        use_enum_values = True


class ConversationMessage(BaseModel):
    """Single message in a conversation."""
    role: str  # user, assistant, system
    content: str
    timestamp: str
    metadata: Dict[str, Any] = {}


class ConversationState(BaseModel):
    """Complete conversation state."""
    session_id: str
    messages: List[ConversationMessage] = []
    preferences: UserPreferences = UserPreferences()
    recommendations: List[str] = []  # List of vehicle IDs
    stage: str = "greeting"  # greeting, gathering, searching, comparing, finalizing
    turn_count: int = 0
    total_cost: float = 0.0


class VehicleRecommendation(BaseModel):
    """Recommendation with reasoning."""
    vehicle: Vehicle
    match_score: float = Field(ge=0, le=1)
    reasoning: str
    pros_for_user: List[str] = []
    cons_for_user: List[str] = []


class AgentResponse(BaseModel):
    """Response from the conversation agent."""
    message: str
    recommendations: List[VehicleRecommendation] = []
    requires_clarification: bool = False
    clarification_questions: List[str] = []
    stage: str
    confidence: float = Field(ge=0, le=1)
    cost: float = 0.0
