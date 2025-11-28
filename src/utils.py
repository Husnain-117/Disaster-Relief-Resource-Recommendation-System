"""
Utility Functions for Disaster Relief Recommendation System
Professional-grade helper functions
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from datetime import datetime


class LocationUtils:
    """Handle location-based calculations"""
    
    # Approximate coordinates for Pakistani cities (lat, long)
    CITY_COORDINATES = {
        'Karachi': (24.8607, 67.0011),
        'Lahore': (31.5204, 74.3587),
        'Islamabad': (33.6844, 73.0479),
        'Peshawar': (34.0151, 71.5249),
        'Quetta': (30.1798, 66.9750),
        'Multan': (30.1575, 71.5249)
    }
    
    @staticmethod
    def get_coordinates(city: str) -> Tuple[float, float]:
        """Get latitude and longitude for a city"""
        return LocationUtils.CITY_COORDINATES.get(city, (0, 0))
    
    @staticmethod
    def haversine_distance(coord1: Tuple[float, float], coord2: Tuple[float, float]) -> float:
        """
        Calculate distance between two points using Haversine formula
        Returns distance in kilometers
        """
        lat1, lon1 = coord1
        lat2, lon2 = coord2
        
        # Earth radius in kilometers
        R = 6371.0
        
        # Convert to radians
        lat1_rad = np.radians(lat1)
        lat2_rad = np.radians(lat2)
        delta_lat = np.radians(lat2 - lat1)
        delta_lon = np.radians(lon2 - lon1)
        
        # Haversine formula
        a = np.sin(delta_lat / 2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        
        distance = R * c
        return distance
    
    @staticmethod
    def calculate_proximity_score(distance_km: float) -> float:
        """
        Convert distance to proximity score (0-1, higher is better)
        Uses inverse exponential decay
        """
        # Normalize distance - closer locations get higher scores
        # Using exponential decay: score = 1 / (1 + distance)
        return 1.0 / (1.0 + distance_km / 100)  # Normalized by 100km


class TemporalUtils:
    """Handle time-based calculations"""
    
    @staticmethod
    def calculate_age_hours(timestamp: pd.Timestamp, reference_time: pd.Timestamp = None) -> float:
        """Calculate age of request in hours"""
        if reference_time is None:
            reference_time = pd.Timestamp.now()
        
        age = reference_time - timestamp
        return age.total_seconds() / 3600  # Convert to hours
    
    @staticmethod
    def temporal_decay(age_hours: float, decay_rate: float = 0.01) -> float:
        """
        Calculate temporal decay factor
        Older requests get lower priority
        
        Formula: decay = e^(-λ * age)
        """
        return np.exp(-decay_rate * age_hours)
    
    @staticmethod
    def is_peak_hour(hour: int) -> bool:
        """Check if hour is peak disaster response time (8 AM - 8 PM)"""
        return 8 <= hour <= 20


class ScoringUtils:
    """Advanced scoring algorithms"""
    
    @staticmethod
    def urgency_weighted_score(urgency: int, sentiment: float) -> float:
        """
        Calculate urgency score weighted by sentiment
        
        Formula: score = urgency × (1 + sentiment_normalized)
        
        Negative sentiment increases urgency (distress signal)
        Positive sentiment slightly decreases relative urgency
        """
        # Normalize sentiment to be more impactful for negative values
        # Negative sentiment should increase urgency
        sentiment_weight = 1.0 - (sentiment * 0.5)  # Range: [0.5, 1.5]
        
        return urgency * sentiment_weight
    
    @staticmethod
    def resource_match_score(need_type: str, available_type: str, 
                            capacity: int, threshold: int = 100) -> float:
        """
        Calculate resource matching score
        
        Perfect match + high capacity = high score
        Partial match + low capacity = low score
        """
        # Type match score
        if need_type == available_type:
            type_score = 1.0
        else:
            # Partial matches (you could make this more sophisticated)
            type_score = 0.3
        
        # Capacity score (normalized)
        capacity_score = min(capacity / threshold, 2.0) / 2.0  # Capped at 2x threshold
        
        # Combined score
        return (type_score * 0.7) + (capacity_score * 0.3)
    
    @staticmethod
    def composite_recommendation_score(urgency_score: float,
                                       proximity_score: float,
                                       resource_match_score: float,
                                       temporal_decay: float,
                                       weights: Dict[str, float] = None) -> float:
        """
        Calculate final composite recommendation score
        
        Combines multiple factors with configurable weights
        """
        if weights is None:
            weights = {
                'urgency': 0.35,
                'proximity': 0.25,
                'resource_match': 0.30,
                'temporal': 0.10
            }
        
        score = (
            urgency_score * weights['urgency'] +
            proximity_score * weights['proximity'] +
            resource_match_score * weights['resource_match'] +
            temporal_decay * weights['temporal']
        )
        
        return score


class DataValidator:
    """Validate data quality and constraints"""
    
    @staticmethod
    def validate_urgency_level(urgency: int) -> bool:
        """Validate urgency is in range [1, 5]"""
        return 1 <= urgency <= 5
    
    @staticmethod
    def validate_sentiment_score(sentiment: float) -> bool:
        """Validate sentiment is in range [-1, 1]"""
        return -1.0 <= sentiment <= 1.0
    
    @staticmethod
    def validate_capacity(capacity: int) -> bool:
        """Validate capacity is positive"""
        return capacity > 0
    
    @staticmethod
    def validate_need_type(need_type: str) -> bool:
        """Validate need type is recognized"""
        valid_types = {'food', 'shelter', 'medical', 'donation', 'volunteer'}
        return need_type.lower() in valid_types


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """
    Normalize scores to [0, 1] range using min-max normalization
    """
    if len(scores) == 0:
        return scores
    
    min_score = np.min(scores)
    max_score = np.max(scores)
    
    if max_score == min_score:
        return np.ones_like(scores)
    
    return (scores - min_score) / (max_score - min_score)


def format_recommendation_output(request_id: str, recommendations: List[Dict]) -> str:
    """
    Format recommendations for readable output
    """
    output = f"\n{'='*80}\n"
    output += f"🎯 RECOMMENDATIONS FOR REQUEST: {request_id}\n"
    output += f"{'='*80}\n\n"
    
    if not recommendations:
        output += "❌ No recommendations found.\n"
        return output
    
    for i, rec in enumerate(recommendations, 1):
        output += f"{i}. Resource ID: {rec.get('resource_id', 'N/A')}\n"
        output += f"   Type: {rec.get('resource_type', 'N/A')}\n"
        output += f"   Capacity: {rec.get('capacity', 0)} units\n"
        output += f"   Location: {rec.get('location', 'N/A')}\n"
        output += f"   Match Score: {rec.get('score', 0):.3f}\n"
        output += f"   Distance: {rec.get('distance', 0):.1f} km\n"
        
        # Explanation
        if 'explanation' in rec:
            output += f"   💡 Why: {rec['explanation']}\n"
        
        output += "\n"
    
    return output


# Export all utilities
__all__ = [
    'LocationUtils',
    'TemporalUtils', 
    'ScoringUtils',
    'DataValidator',
    'normalize_scores',
    'format_recommendation_output'
]
