"""
FastAPI REST API for the Vehicle Recommendation Agent.
"""
import logging
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agents.conversation_agent import ConversationAgent
from data.models import VehicleRecommendation

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global agent instance
agent: Optional[ConversationAgent] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup resources."""
    global agent
    logger.info("Initializing Vehicle Recommendation Agent...")
    agent = ConversationAgent()
    logger.info(
        f"Agent initialized with {len(agent.vehicle_matcher.inventory)} vehicles"
    )
    yield
    logger.info("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="Vehicle Recommendation Agent API",
    description="AI-powered conversational agent for vehicle recommendations",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response Models
class StartConversationResponse(BaseModel):
    """Response when starting a new conversation."""
    session_id: str
    message: str = "Conversation started successfully"


class MessageRequest(BaseModel):
    """Request to send a message."""
    session_id: str
    message: str = Field(..., min_length=1, max_length=1000)


class MessageResponse(BaseModel):
    """Response from the agent."""
    message: str
    stage: str
    confidence: float
    requires_clarification: bool
    clarification_questions: List[str] = []
    recommendations: List[dict] = []
    cost: float


class CompareRequest(BaseModel):
    """Request to compare vehicles."""
    session_id: str
    vehicle_ids: List[str] = Field(..., min_length=2, max_length=5)


class CompareResponse(BaseModel):
    """Comparison response."""
    comparison: str
    vehicles_compared: List[str]


class SessionStatsResponse(BaseModel):
    """Session statistics response."""
    session_id: str
    turn_count: int
    stage: str
    total_cost: float
    preference_completeness: float
    num_recommendations: int
    preferences: dict


class InventoryStatsResponse(BaseModel):
    """Inventory statistics response."""
    total: int
    price_range: dict
    fuel_types: dict
    vehicle_types: dict


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    agent_ready: bool
    inventory_size: int


# API Endpoints
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health and agent status."""
    return HealthResponse(
        status="healthy",
        agent_ready=agent is not None,
        inventory_size=len(agent.vehicle_matcher.inventory) if agent else 0
    )


@app.post(
    "/conversation/start",
    response_model=StartConversationResponse,
    tags=["Conversation"]
)
async def start_conversation():
    """Start a new conversation session."""
    if not agent:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized"
        )

    session_id = agent.start_conversation()
    return StartConversationResponse(session_id=session_id)


@app.post(
    "/conversation/message",
    response_model=MessageResponse,
    tags=["Conversation"]
)
async def send_message(request: MessageRequest):
    """Send a message and get a response from the agent."""
    if not agent:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized"
        )

    session = agent.get_session(request.session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {request.session_id} not found"
        )

    try:
        response = agent.process_message(request.session_id, request.message)

        # Convert recommendations to dict format
        recommendations = []
        for rec in response.recommendations:
            recommendations.append({
                "vehicle_id": rec.vehicle.id,
                "name": f"{rec.vehicle.year} {rec.vehicle.make} {rec.vehicle.model}",
                "price": rec.vehicle.price,
                "match_score": rec.match_score,
                "reasoning": rec.reasoning,
                "pros": rec.pros_for_user,
                "cons": rec.cons_for_user
            })

        return MessageResponse(
            message=response.message,
            stage=response.stage,
            confidence=response.confidence,
            requires_clarification=response.requires_clarification,
            clarification_questions=response.clarification_questions,
            recommendations=recommendations,
            cost=response.cost
        )

    except Exception as e:
        logger.error(f"Error processing message: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process message"
        )


@app.get(
    "/conversation/{session_id}/recommendations",
    response_model=List[dict],
    tags=["Conversation"]
)
async def get_recommendations(session_id: str):
    """Get current recommendations for a session."""
    if not agent:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized"
        )

    session = agent.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found"
        )

    recommendations = agent.get_recommendations(session_id)
    return [
        {
            "vehicle_id": rec.vehicle.id,
            "name": f"{rec.vehicle.year} {rec.vehicle.make} {rec.vehicle.model}",
            "price": rec.vehicle.price,
            "fuel_type": rec.vehicle.fuel_type,
            "vehicle_type": rec.vehicle.vehicle_type,
            "match_score": rec.match_score,
            "reasoning": rec.reasoning,
            "pros": rec.pros_for_user,
            "cons": rec.cons_for_user,
            "features": rec.vehicle.features
        }
        for rec in recommendations
    ]


@app.post(
    "/conversation/compare",
    response_model=CompareResponse,
    tags=["Conversation"]
)
async def compare_vehicles(request: CompareRequest):
    """Compare selected vehicles."""
    if not agent:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized"
        )

    session = agent.get_session(request.session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {request.session_id} not found"
        )

    comparison = agent.compare_vehicles(request.session_id, request.vehicle_ids)
    return CompareResponse(
        comparison=comparison,
        vehicles_compared=request.vehicle_ids
    )


@app.get(
    "/conversation/{session_id}/stats",
    response_model=SessionStatsResponse,
    tags=["Conversation"]
)
async def get_session_stats(session_id: str):
    """Get statistics for a conversation session."""
    if not agent:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized"
        )

    stats = agent.get_session_stats(session_id)
    if not stats:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found"
        )

    return SessionStatsResponse(**stats)


@app.delete(
    "/conversation/{session_id}",
    response_model=SessionStatsResponse,
    tags=["Conversation"]
)
async def end_conversation(session_id: str):
    """End a conversation and get final stats."""
    if not agent:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized"
        )

    stats = agent.end_conversation(session_id)
    if not stats:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found"
        )

    return SessionStatsResponse(**stats)


@app.get(
    "/inventory/stats",
    response_model=InventoryStatsResponse,
    tags=["Inventory"]
)
async def get_inventory_stats():
    """Get statistics about the vehicle inventory."""
    if not agent:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized"
        )

    stats = agent.vehicle_matcher.get_inventory_stats()
    return InventoryStatsResponse(**stats)


@app.get("/inventory/vehicles", tags=["Inventory"])
async def list_vehicles(
    fuel_type: Optional[str] = None,
    vehicle_type: Optional[str] = None,
    max_price: Optional[float] = None,
    min_price: Optional[float] = None
):
    """List vehicles with optional filters."""
    if not agent:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized"
        )

    vehicles = agent.vehicle_matcher.inventory

    # Apply filters
    if fuel_type:
        vehicles = [v for v in vehicles if v.fuel_type == fuel_type]
    if vehicle_type:
        vehicles = [v for v in vehicles if v.vehicle_type == vehicle_type]
    if max_price:
        vehicles = [v for v in vehicles if v.price <= max_price]
    if min_price:
        vehicles = [v for v in vehicles if v.price >= min_price]

    return [
        {
            "id": v.id,
            "name": f"{v.year} {v.make} {v.model}",
            "price": v.price,
            "fuel_type": v.fuel_type,
            "vehicle_type": v.vehicle_type,
            "seating_capacity": v.seating_capacity,
            "safety_rating": v.safety_rating,
            "reliability_rating": v.reliability_rating
        }
        for v in vehicles
    ]


# LLM stats endpoint for cost tracking
@app.get("/stats/llm", tags=["Statistics"])
async def get_llm_stats():
    """Get LLM usage statistics."""
    if not agent:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized"
        )

    return agent.llm.get_stats()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
