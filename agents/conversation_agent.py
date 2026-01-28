"""
Conversation Agent - Main orchestrator for the vehicle recommendation system.
"""
import json
import logging
import uuid
from datetime import datetime
from typing import Optional, Dict, Any

from data.models import (
    UserPreferences, ConversationState, ConversationMessage,
    AgentResponse, VehicleRecommendation
)
from llm.multi_provider import LLMProvider
from llm.prompts import CONVERSATION_ORCHESTRATOR_PROMPT, CLARIFICATION_PROMPT
from agents.preference_extractor import PreferenceExtractor
from agents.vehicle_matcher import VehicleMatcher

logger = logging.getLogger(__name__)


class ConversationAgent:
    """
    Main conversation orchestrator that coordinates between sub-agents.

    Manages the conversation flow through stages:
    - greeting: Initial welcome
    - gathering: Collecting user preferences
    - searching: Finding matching vehicles
    - comparing: Helping user compare options
    - finalizing: Wrapping up with recommendations
    """

    # Thresholds for stage transitions
    MIN_COMPLETENESS_FOR_SEARCH = 0.4
    MAX_GATHERING_TURNS = 8

    def __init__(
        self,
        llm_provider: Optional[LLMProvider] = None,
        inventory_path: Optional[str] = None
    ):
        """
        Initialize the conversation agent.

        Args:
            llm_provider: Shared LLM provider instance
            inventory_path: Path to vehicle inventory JSON
        """
        self.llm = llm_provider or LLMProvider()
        self.preference_extractor = PreferenceExtractor(self.llm)
        self.vehicle_matcher = VehicleMatcher(self.llm, inventory_path)

        # Active conversation sessions
        self.sessions: Dict[str, ConversationState] = {}

    def start_conversation(self) -> str:
        """
        Start a new conversation session.

        Returns:
            Session ID for the new conversation
        """
        session_id = str(uuid.uuid4())

        self.sessions[session_id] = ConversationState(
            session_id=session_id,
            messages=[],
            preferences=UserPreferences(),
            stage="greeting",
            turn_count=0
        )

        logger.info(f"Started new conversation session: {session_id}")
        return session_id

    def get_session(self, session_id: str) -> Optional[ConversationState]:
        """Get conversation state for a session."""
        return self.sessions.get(session_id)

    def process_message(
        self,
        session_id: str,
        user_message: str
    ) -> AgentResponse:
        """
        Process a user message and generate a response.

        Args:
            session_id: The conversation session ID
            user_message: The user's message

        Returns:
            AgentResponse with message and any recommendations
        """
        # Get or create session
        if session_id not in self.sessions:
            session_id = self.start_conversation()

        state = self.sessions[session_id]
        total_cost = 0.0

        # Add user message to history
        state.messages.append(ConversationMessage(
            role="user",
            content=user_message,
            timestamp=datetime.now().isoformat()
        ))
        state.turn_count += 1

        # Extract preferences from the message
        if state.stage in ["greeting", "gathering"]:
            updated_prefs, extract_cost = self.preference_extractor.extract_preferences(
                user_message, state.preferences
            )
            state.preferences = updated_prefs
            total_cost += extract_cost

        # Determine if we should transition stages
        self._update_stage(state)

        # Generate recommendations if in searching/comparing stage
        recommendations = []
        if state.stage in ["searching", "comparing", "finalizing"]:
            recommendations, match_cost = self.vehicle_matcher.rank_vehicles(
                state.preferences, top_k=3
            )
            total_cost += match_cost
            state.recommendations = [r.vehicle.id for r in recommendations]

        # Check if clarification is needed
        requires_clarification, clarification_questions = self._check_clarification(state)

        # Generate conversational response
        response_text, response_cost = self._generate_response(
            state, user_message, recommendations, clarification_questions
        )
        total_cost += response_cost

        # Add assistant response to history
        state.messages.append(ConversationMessage(
            role="assistant",
            content=response_text,
            timestamp=datetime.now().isoformat(),
            metadata={"cost": total_cost}
        ))

        # Update total cost
        state.total_cost += total_cost

        # Calculate confidence based on preference completeness
        completeness = self.preference_extractor.calculate_preference_completeness(
            state.preferences
        )

        return AgentResponse(
            message=response_text,
            recommendations=recommendations,
            requires_clarification=requires_clarification,
            clarification_questions=clarification_questions,
            stage=state.stage,
            confidence=completeness,
            cost=total_cost
        )

    def _update_stage(self, state: ConversationState) -> None:
        """Update conversation stage based on current state."""
        completeness = self.preference_extractor.calculate_preference_completeness(
            state.preferences
        )

        if state.stage == "greeting":
            # Move to gathering after first exchange
            state.stage = "gathering"

        elif state.stage == "gathering":
            # Move to searching when we have enough info or max turns reached
            if (completeness >= self.MIN_COMPLETENESS_FOR_SEARCH or
                state.turn_count >= self.MAX_GATHERING_TURNS):
                state.stage = "searching"

        elif state.stage == "searching":
            # Move to comparing if we have recommendations
            if state.recommendations:
                state.stage = "comparing"

        elif state.stage == "comparing":
            # Move to finalizing based on conversation flow
            # (This would be enhanced with intent detection)
            if state.turn_count > 10:
                state.stage = "finalizing"

    def _check_clarification(
        self,
        state: ConversationState
    ) -> tuple[bool, list[str]]:
        """Check if clarification is needed before proceeding."""
        if state.stage not in ["gathering", "searching"]:
            return False, []

        missing = self.preference_extractor.get_missing_critical_preferences(
            state.preferences
        )

        if missing and state.turn_count < self.MAX_GATHERING_TURNS:
            # Generate clarification questions
            questions = []
            if "budget" in missing:
                questions.append("What's your budget range for this vehicle?")
            if "primary_use" in missing:
                questions.append(
                    "What will you primarily use this vehicle for - "
                    "commuting, family trips, adventure, or something else?"
                )
            if "seating_needs" in missing:
                questions.append("How many passengers do you typically need to accommodate?")

            return True, questions[:2]  # Max 2 questions at a time

        return False, []

    def _generate_response(
        self,
        state: ConversationState,
        user_message: str,
        recommendations: list[VehicleRecommendation],
        clarification_questions: list[str]
    ) -> tuple[str, float]:
        """Generate the conversational response."""
        # Format conversation history
        history_text = ""
        for msg in state.messages[-6:]:  # Last 6 messages for context
            role = "User" if msg.role == "user" else "Assistant"
            history_text += f"{role}: {msg.content}\n"

        # Format preferences
        prefs_dict = state.preferences.model_dump(exclude_none=True)
        prefs_text = json.dumps(prefs_dict, indent=2) if prefs_dict else "None collected yet"

        # Build prompt
        prompt = CONVERSATION_ORCHESTRATOR_PROMPT.format(
            stage=state.stage,
            preferences=prefs_text,
            num_vehicles=len(self.vehicle_matcher.inventory),
            conversation_history=history_text,
            user_message=user_message
        )

        # Add recommendations context if available
        if recommendations:
            rec_text = "\n\nTop recommendations to discuss:\n"
            for i, rec in enumerate(recommendations, 1):
                v = rec.vehicle
                rec_text += (
                    f"{i}. {v.year} {v.make} {v.model} - ${v.price:,.0f} "
                    f"(Match: {rec.match_score:.0%})\n"
                    f"   {rec.reasoning}\n"
                )
            prompt += rec_text

        # Add clarification context
        if clarification_questions:
            prompt += f"\n\nConsider asking about: {', '.join(clarification_questions)}"

        try:
            result = self.llm.generate(
                prompt=prompt,
                temperature=0.7,
                max_tokens=500
            )
            return result["content"], result.get("cost", 0.0)
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            return (
                "I apologize, but I'm having trouble processing that. "
                "Could you tell me more about what kind of vehicle you're looking for?",
                0.0
            )

    def get_recommendations(
        self,
        session_id: str
    ) -> list[VehicleRecommendation]:
        """Get current recommendations for a session."""
        state = self.sessions.get(session_id)
        if not state or not state.recommendations:
            return []

        # Re-rank to get full recommendation objects
        recommendations, _ = self.vehicle_matcher.rank_vehicles(
            state.preferences, top_k=5
        )
        return recommendations

    def compare_vehicles(
        self,
        session_id: str,
        vehicle_ids: list[str]
    ) -> str:
        """Generate comparison between specified vehicles."""
        state = self.sessions.get(session_id)
        if not state:
            return "Session not found."

        comparison, cost = self.vehicle_matcher.compare_vehicles(
            state.preferences, vehicle_ids
        )
        state.total_cost += cost
        return comparison

    def get_session_stats(self, session_id: str) -> Dict[str, Any]:
        """Get statistics for a conversation session."""
        state = self.sessions.get(session_id)
        if not state:
            return {}

        completeness = self.preference_extractor.calculate_preference_completeness(
            state.preferences
        )

        return {
            "session_id": session_id,
            "turn_count": state.turn_count,
            "stage": state.stage,
            "total_cost": state.total_cost,
            "preference_completeness": completeness,
            "num_recommendations": len(state.recommendations),
            "preferences": state.preferences.model_dump(exclude_none=True)
        }

    def end_conversation(self, session_id: str) -> Dict[str, Any]:
        """End a conversation and return final stats."""
        stats = self.get_session_stats(session_id)
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"Ended conversation session: {session_id}")
        return stats
