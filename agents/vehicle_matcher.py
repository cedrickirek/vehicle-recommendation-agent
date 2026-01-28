"""
Vehicle Matcher Agent - Matches user preferences to vehicle inventory.
"""
import json
import logging
from typing import Optional
from pathlib import Path

from data.models import (
    Vehicle, UserPreferences, VehicleRecommendation
)
from llm.multi_provider import LLMProvider
from llm.prompts import VEHICLE_MATCHING_PROMPT, COMPARISON_AGENT_PROMPT

logger = logging.getLogger(__name__)


class VehicleMatcher:
    """Matches user preferences against vehicle inventory."""

    def __init__(
        self,
        llm_provider: Optional[LLMProvider] = None,
        inventory_path: Optional[str] = None
    ):
        """
        Initialize the vehicle matcher.

        Args:
            llm_provider: LLM provider instance
            inventory_path: Path to vehicle inventory JSON file
        """
        self.llm = llm_provider or LLMProvider()
        self.inventory: list[Vehicle] = []

        # Load inventory
        if inventory_path is None:
            inventory_path = Path(__file__).parent.parent / "data" / "sample_vehicles.json"
        self._load_inventory(inventory_path)

    def _load_inventory(self, path: str | Path) -> None:
        """Load vehicle inventory from JSON file."""
        try:
            with open(path, "r") as f:
                data = json.load(f)
            self.inventory = [Vehicle(**v) for v in data]
            logger.info(f"Loaded {len(self.inventory)} vehicles from inventory")
        except Exception as e:
            logger.error(f"Failed to load inventory: {e}")
            self.inventory = []

    def pre_filter_vehicles(
        self,
        preferences: UserPreferences
    ) -> list[Vehicle]:
        """
        Pre-filter vehicles based on hard constraints before LLM ranking.

        Args:
            preferences: User preferences for filtering

        Returns:
            List of vehicles that pass basic filters
        """
        filtered = []

        for vehicle in self.inventory:
            # Budget filter
            if preferences.budget_max is not None:
                if vehicle.price > preferences.budget_max * 1.1:  # 10% buffer
                    continue
            if preferences.budget_min is not None:
                if vehicle.price < preferences.budget_min * 0.8:  # 20% buffer below
                    continue

            # Fuel type filter
            if preferences.preferred_fuel_types:
                if vehicle.fuel_type not in preferences.preferred_fuel_types:
                    continue

            # Vehicle type filter
            if preferences.preferred_vehicle_types:
                if vehicle.vehicle_type not in preferences.preferred_vehicle_types:
                    continue

            # Seating capacity filter
            min_seats = preferences.min_seating_capacity or preferences.family_size
            if min_seats is not None:
                if vehicle.seating_capacity < min_seats:
                    continue

            # Excluded brands filter
            if preferences.excluded_brands:
                if vehicle.make.lower() in [b.lower() for b in preferences.excluded_brands]:
                    continue

            # Safety rating filter
            if preferences.min_safety_rating > 0:
                if vehicle.safety_rating < preferences.min_safety_rating:
                    continue

            # Reliability rating filter
            if preferences.min_reliability_rating > 0:
                if vehicle.reliability_rating < preferences.min_reliability_rating:
                    continue

            filtered.append(vehicle)

        logger.info(
            f"Pre-filtered to {len(filtered)}/{len(self.inventory)} vehicles"
        )
        return filtered

    def rank_vehicles(
        self,
        preferences: UserPreferences,
        vehicles: Optional[list[Vehicle]] = None,
        top_k: int = 5
    ) -> tuple[list[VehicleRecommendation], float]:
        """
        Rank vehicles using LLM based on preference match.

        Args:
            preferences: User preferences
            vehicles: Vehicles to rank (uses pre-filtered if None)
            top_k: Maximum number of recommendations to return

        Returns:
            Tuple of (list of recommendations, cost)
        """
        if vehicles is None:
            vehicles = self.pre_filter_vehicles(preferences)

        if not vehicles:
            logger.warning("No vehicles to rank after filtering")
            return [], 0.0

        # Prepare vehicle info for prompt
        vehicle_info = []
        for v in vehicles:
            vehicle_info.append({
                "id": v.id,
                "make": v.make,
                "model": v.model,
                "year": v.year,
                "price": v.price,
                "fuel_type": v.fuel_type,
                "vehicle_type": v.vehicle_type,
                "seating_capacity": v.seating_capacity,
                "mpg_combined": v.mpg_combined,
                "range_miles": v.range_miles,
                "safety_rating": v.safety_rating,
                "reliability_rating": v.reliability_rating,
                "features": v.features,
                "pros": v.pros,
                "cons": v.cons
            })

        # Format prompt
        prompt = VEHICLE_MATCHING_PROMPT.format(
            preferences=json.dumps(preferences.model_dump(exclude_none=True), indent=2),
            vehicle_info=json.dumps(vehicle_info, indent=2)
        )

        try:
            result = self.llm.generate(
                prompt=prompt,
                temperature=0.3,
                max_tokens=2000,
                json_mode=True
            )

            rankings = json.loads(result["content"])
            cost = result.get("cost", 0.0)

            # Convert to VehicleRecommendation objects
            recommendations = []
            vehicle_map = {v.id: v for v in vehicles}

            for rank in rankings[:top_k]:
                vehicle_id = rank.get("vehicle_id")
                if vehicle_id in vehicle_map:
                    rec = VehicleRecommendation(
                        vehicle=vehicle_map[vehicle_id],
                        match_score=rank.get("match_score", 0.0),
                        reasoning=rank.get("reasoning", ""),
                        pros_for_user=rank.get("pros_for_user", []),
                        cons_for_user=rank.get("cons_for_user", [])
                    )
                    recommendations.append(rec)

            logger.info(f"Generated {len(recommendations)} recommendations")
            return recommendations, cost

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM ranking response: {e}")
            return [], 0.0
        except Exception as e:
            logger.error(f"Vehicle ranking failed: {e}")
            return [], 0.0

    def compare_vehicles(
        self,
        preferences: UserPreferences,
        vehicle_ids: list[str]
    ) -> tuple[str, float]:
        """
        Generate a comparison between selected vehicles.

        Args:
            preferences: User preferences for context
            vehicle_ids: IDs of vehicles to compare

        Returns:
            Tuple of (comparison text, cost)
        """
        # Get vehicles by ID
        vehicle_map = {v.id: v for v in self.inventory}
        vehicles_to_compare = [
            vehicle_map[vid] for vid in vehicle_ids if vid in vehicle_map
        ]

        if len(vehicles_to_compare) < 2:
            return "I need at least two vehicles to compare.", 0.0

        # Format vehicles for prompt
        vehicles_info = []
        for v in vehicles_to_compare:
            vehicles_info.append({
                "id": v.id,
                "name": f"{v.year} {v.make} {v.model}",
                "price": v.price,
                "fuel_type": v.fuel_type,
                "mpg_combined": v.mpg_combined,
                "range_miles": v.range_miles,
                "safety_rating": v.safety_rating,
                "reliability_rating": v.reliability_rating,
                "pros": v.pros,
                "cons": v.cons
            })

        prompt = COMPARISON_AGENT_PROMPT.format(
            preferences=json.dumps(preferences.model_dump(exclude_none=True), indent=2),
            vehicles=json.dumps(vehicles_info, indent=2)
        )

        try:
            result = self.llm.generate(
                prompt=prompt,
                temperature=0.7,
                max_tokens=500
            )
            return result["content"], result.get("cost", 0.0)
        except Exception as e:
            logger.error(f"Vehicle comparison failed: {e}")
            return "I'm having trouble comparing these vehicles right now.", 0.0

    def get_vehicle_by_id(self, vehicle_id: str) -> Optional[Vehicle]:
        """Get a specific vehicle by ID."""
        for v in self.inventory:
            if v.id == vehicle_id:
                return v
        return None

    def get_inventory_stats(self) -> dict:
        """Get statistics about the current inventory."""
        if not self.inventory:
            return {"total": 0}

        prices = [v.price for v in self.inventory]
        fuel_types = {}
        vehicle_types = {}

        for v in self.inventory:
            fuel_types[v.fuel_type] = fuel_types.get(v.fuel_type, 0) + 1
            vehicle_types[v.vehicle_type] = vehicle_types.get(v.vehicle_type, 0) + 1

        return {
            "total": len(self.inventory),
            "price_range": {"min": min(prices), "max": max(prices)},
            "fuel_types": fuel_types,
            "vehicle_types": vehicle_types
        }
