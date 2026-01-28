"""
Preference Extractor Agent - Extracts user preferences from conversation.
"""
import json
import logging
from typing import Dict, Any, Optional

from data.models import UserPreferences
from llm.multi_provider import LLMProvider
from llm.prompts import PREFERENCE_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)


class PreferenceExtractor:
    """Extracts and updates user preferences from conversation messages."""

    def __init__(self, llm_provider: Optional[LLMProvider] = None):
        """
        Initialize the preference extractor.

        Args:
            llm_provider: LLM provider instance (creates default if not provided)
        """
        self.llm = llm_provider or LLMProvider()

    def extract_preferences(
        self,
        user_message: str,
        current_preferences: UserPreferences
    ) -> tuple[UserPreferences, float]:
        """
        Extract preferences from a user message and merge with existing preferences.

        Args:
            user_message: The user's message to analyze
            current_preferences: Current accumulated preferences

        Returns:
            Tuple of (updated preferences, extraction cost)
        """
        # Format current preferences for the prompt
        current_prefs_dict = current_preferences.model_dump(exclude_none=True)
        current_prefs_str = json.dumps(current_prefs_dict, indent=2)

        # Build the extraction prompt
        prompt = PREFERENCE_EXTRACTION_PROMPT.format(
            current_preferences=current_prefs_str,
            user_message=user_message
        )

        try:
            # Call LLM for extraction
            result = self.llm.generate(
                prompt=prompt,
                temperature=0.1,  # Low temperature for consistent extraction
                max_tokens=500,
                json_mode=True
            )

            # Parse the extracted preferences
            extracted = json.loads(result["content"])
            cost = result.get("cost", 0.0)

            # Merge extracted preferences with current ones
            updated_preferences = self._merge_preferences(
                current_preferences, extracted
            )

            logger.info(f"Extracted preferences: {extracted}")
            return updated_preferences, cost

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse LLM response as JSON: {e}")
            return current_preferences, 0.0
        except Exception as e:
            logger.error(f"Preference extraction failed: {e}")
            return current_preferences, 0.0

    def _merge_preferences(
        self,
        current: UserPreferences,
        extracted: Dict[str, Any]
    ) -> UserPreferences:
        """
        Merge extracted preferences into current preferences.

        Args:
            current: Current user preferences
            extracted: Newly extracted preference values

        Returns:
            Updated UserPreferences object
        """
        # Get current preferences as dict
        current_dict = current.model_dump()

        # Update with extracted values
        for key, value in extracted.items():
            if key in current_dict and value is not None:
                # For list fields, extend rather than replace
                if isinstance(current_dict[key], list) and isinstance(value, list):
                    # Merge and deduplicate
                    merged = list(set(current_dict[key] + value))
                    current_dict[key] = merged
                else:
                    current_dict[key] = value

        # Create updated preferences object
        try:
            return UserPreferences(**current_dict)
        except Exception as e:
            logger.warning(f"Failed to create updated preferences: {e}")
            return current

    def get_missing_critical_preferences(
        self,
        preferences: UserPreferences
    ) -> list[str]:
        """
        Identify critical missing preferences.

        Args:
            preferences: Current user preferences

        Returns:
            List of missing critical preference names
        """
        missing = []

        # Budget is critical
        if preferences.budget_max is None and preferences.budget_min is None:
            missing.append("budget")

        # Primary use helps narrow recommendations
        if preferences.primary_use is None:
            missing.append("primary_use")

        # Seating capacity for family needs
        if (preferences.min_seating_capacity is None and
            preferences.family_size is None):
            missing.append("seating_needs")

        return missing

    def calculate_preference_completeness(
        self,
        preferences: UserPreferences
    ) -> float:
        """
        Calculate how complete the user's preferences are.

        Args:
            preferences: Current user preferences

        Returns:
            Completeness score from 0.0 to 1.0
        """
        weights = {
            "budget": 0.25,
            "vehicle_type": 0.15,
            "fuel_type": 0.10,
            "seating": 0.15,
            "primary_use": 0.15,
            "features": 0.10,
            "brand_preferences": 0.10
        }

        score = 0.0

        # Budget
        if preferences.budget_max is not None or preferences.budget_min is not None:
            score += weights["budget"]

        # Vehicle type
        if preferences.preferred_vehicle_types:
            score += weights["vehicle_type"]

        # Fuel type
        if preferences.preferred_fuel_types:
            score += weights["fuel_type"]

        # Seating
        if (preferences.min_seating_capacity is not None or
            preferences.family_size is not None):
            score += weights["seating"]

        # Primary use
        if preferences.primary_use is not None:
            score += weights["primary_use"]

        # Features
        if preferences.must_have_features or preferences.priority_features:
            score += weights["features"]

        # Brand preferences
        if preferences.preferred_brands or preferences.excluded_brands:
            score += weights["brand_preferences"]

        return score
