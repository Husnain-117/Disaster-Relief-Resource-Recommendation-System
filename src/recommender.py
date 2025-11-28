"""
Disaster Relief Resource Recommendation Engine
Hybrid approach: Rule-based + ML-based recommendations
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

from utils import LocationUtils, TemporalUtils, ScoringUtils, format_recommendation_output


class BaseRecommender:
    """Base class for recommendation systems"""
    
    def __init__(self, name: str):
        self.name = name
        self.recommendations_cache = {}
    
    def recommend(self, request_data: Dict, resource_data: pd.DataFrame, top_k: int = 5) -> List[Dict]:
        """
        Generate recommendations for a request
        
        Args:
            request_data: Dictionary with request details
            resource_data: DataFrame with available resources
            top_k: Number of recommendations to return
            
        Returns:
            List of recommended resources with scores
        """
        raise NotImplementedError("Subclasses must implement recommend()")
    
    def batch_recommend(self, requests_df: pd.DataFrame, resources_df: pd.DataFrame, 
                       top_k: int = 5) -> Dict[str, List[Dict]]:
        """
        Generate recommendations for multiple requests
        """
        recommendations = {}
        
        for idx, request in requests_df.iterrows():
            request_dict = request.to_dict()
            recs = self.recommend(request_dict, resources_df, top_k)
            recommendations[request['request_id']] = recs
        
        return recommendations


class RuleBasedRecommender(BaseRecommender):
    """
    Rule-based recommendation system
    Uses hand-crafted rules and scoring functions
    """
    
    def __init__(self, score_weights: Dict[str, float] = None):
        super().__init__("Rule-Based Recommender")
        
        # Default weights
        self.weights = score_weights or {
            'urgency': 0.35,
            'proximity': 0.25,
            'resource_match': 0.30,
            'temporal': 0.10
        }
    
    def calculate_distance(self, request_location: str, resource_location: str) -> float:
        """Calculate distance between request and resource locations"""
        req_coords = LocationUtils.get_coordinates(request_location)
        res_coords = LocationUtils.get_coordinates(resource_location)
        
        return LocationUtils.haversine_distance(req_coords, res_coords)
    
    def score_resource(self, request: Dict, resource: Dict) -> Tuple[float, str]:
        """
        Score a single resource for a given request
        
        Returns:
            (score, explanation)
        """
        # 1. Urgency Score
        urgency_score = ScoringUtils.urgency_weighted_score(
            request['urgency_level'],
            request['sentiment_score']
        ) / 10.0  # Normalize to [0, 1] range
        
        # 2. Proximity Score
        distance = self.calculate_distance(request['location'], resource['location'])
        proximity_score = LocationUtils.calculate_proximity_score(distance)
        
        # 3. Resource Match Score
        resource_match = ScoringUtils.resource_match_score(
            request['need_type'],
            resource['available_resources'],
            resource['resource_capacity']
        )
        
        # 4. Temporal Decay
        request_age = TemporalUtils.calculate_age_hours(
            pd.Timestamp(request['timestamp'])
        )
        temporal_score = TemporalUtils.temporal_decay(request_age)
        
        # Composite Score
        final_score = ScoringUtils.composite_recommendation_score(
            urgency_score,
            proximity_score,
            resource_match,
            temporal_score,
            self.weights
        )
        
        # Generate explanation
        match_type = "Perfect" if request['need_type'] == resource['available_resources'] else "Partial"
        explanation = (
            f"{match_type} match | "
            f"Distance: {distance:.1f}km | "
            f"Urgency: {request['urgency_level']}/5 | "
            f"Capacity: {resource['resource_capacity']} units"
        )
        
        return final_score, explanation, distance
    
    def recommend(self, request_data: Dict, resource_data: pd.DataFrame, top_k: int = 5) -> List[Dict]:
        """Generate rule-based recommendations"""
        
        recommendations = []
        
        for idx, resource in resource_data.iterrows():
            resource_dict = resource.to_dict()
            
            # Score this resource
            score, explanation, distance = self.score_resource(request_data, resource_dict)
            
            recommendations.append({
                'resource_id': resource_dict['request_id'],
                'resource_type': resource_dict['available_resources'],
                'capacity': resource_dict['resource_capacity'],
                'location': resource_dict['location'],
                'score': score,
                'distance': distance,
                'explanation': explanation,
                'method': 'Rule-Based'
            })
        
        # Sort by score (descending)
        recommendations.sort(key=lambda x: x['score'], reverse=True)
        
        return recommendations[:top_k]


class MLBasedRecommender(BaseRecommender):
    """
    ML-based recommendation system
    Uses cosine similarity on feature vectors
    """
    
    def __init__(self, feature_columns: List[str] = None):
        super().__init__("ML-Based Recommender")
        
        self.feature_columns = feature_columns or [
            'urgency_level', 'resource_capacity', 'sentiment_score',
            'urgency_weighted_score', 'temporal_decay', 'resource_type_match',
            'capacity_normalized', 'urgency_normalized'
        ]
        
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        Extract and normalize features for ML model
        """
        # Select available features
        available_features = [col for col in self.feature_columns if col in df.columns]
        
        if not available_features:
            # Fallback to basic features
            available_features = ['urgency_level', 'resource_capacity', 'sentiment_score']
        
        features = df[available_features].fillna(0).values
        
        # Normalize
        if not self.is_fitted:
            features_scaled = self.scaler.fit_transform(features)
            self.is_fitted = True
        else:
            features_scaled = self.scaler.transform(features)
        
        return features_scaled
    
    def calculate_similarity(self, request_features: np.ndarray, 
                           resource_features: np.ndarray) -> np.ndarray:
        """
        Calculate cosine similarity between request and resources
        """
        # Reshape if needed
        if request_features.ndim == 1:
            request_features = request_features.reshape(1, -1)
        
        similarities = cosine_similarity(request_features, resource_features)
        
        return similarities.flatten()
    
    def recommend(self, request_data: Dict, resource_data: pd.DataFrame, top_k: int = 5) -> List[Dict]:
        """Generate ML-based recommendations"""
        
        # Create request dataframe
        request_df = pd.DataFrame([request_data])
        
        # Prepare features
        request_features = self.prepare_features(request_df)
        resource_features = self.prepare_features(resource_data)
        
        # Calculate similarities
        similarities = self.calculate_similarity(request_features, resource_features)
        
        # Create recommendations
        recommendations = []
        
        for idx, (resource_idx, similarity) in enumerate(zip(resource_data.index, similarities)):
            resource = resource_data.loc[resource_idx]
            
            # Calculate distance for explanation
            req_coords = LocationUtils.get_coordinates(request_data['location'])
            res_coords = LocationUtils.get_coordinates(resource['location'])
            distance = LocationUtils.haversine_distance(req_coords, res_coords)
            
            match_type = "Perfect" if request_data['need_type'] == resource['available_resources'] else "Partial"
            explanation = (
                f"{match_type} match | "
                f"ML Similarity: {similarity:.3f} | "
                f"Distance: {distance:.1f}km"
            )
            
            recommendations.append({
                'resource_id': resource['request_id'],
                'resource_type': resource['available_resources'],
                'capacity': resource['resource_capacity'],
                'location': resource['location'],
                'score': similarity,
                'distance': distance,
                'explanation': explanation,
                'method': 'ML-Based'
            })
        
        # Sort by similarity score
        recommendations.sort(key=lambda x: x['score'], reverse=True)
        
        return recommendations[:top_k]


class HybridRecommender(BaseRecommender):
    """
    Hybrid recommendation system
    Combines rule-based and ML-based approaches
    """
    
    def __init__(self, rule_weight: float = 0.6, ml_weight: float = 0.4):
        super().__init__("Hybrid Recommender")
        
        self.rule_based = RuleBasedRecommender()
        self.ml_based = MLBasedRecommender()
        
        self.rule_weight = rule_weight
        self.ml_weight = ml_weight
        
        # Ensure weights sum to 1
        total = rule_weight + ml_weight
        self.rule_weight = rule_weight / total
        self.ml_weight = ml_weight / total
    
    def recommend(self, request_data: Dict, resource_data: pd.DataFrame, top_k: int = 5) -> List[Dict]:
        """
        Generate hybrid recommendations by combining both approaches
        """
        # Get recommendations from both systems
        rule_recs = self.rule_based.recommend(request_data, resource_data, top_k * 2)
        ml_recs = self.ml_based.recommend(request_data, resource_data, top_k * 2)
        
        # Create score mapping
        hybrid_scores = {}
        
        # Aggregate scores from rule-based
        for rec in rule_recs:
            resource_id = rec['resource_id']
            hybrid_scores[resource_id] = {
                'rule_score': rec['score'],
                'ml_score': 0,
                'resource_data': rec
            }
        
        # Aggregate scores from ML-based
        for rec in ml_recs:
            resource_id = rec['resource_id']
            if resource_id in hybrid_scores:
                hybrid_scores[resource_id]['ml_score'] = rec['score']
            else:
                hybrid_scores[resource_id] = {
                    'rule_score': 0,
                    'ml_score': rec['score'],
                    'resource_data': rec
                }
        
        # Calculate hybrid scores
        final_recommendations = []
        
        for resource_id, scores in hybrid_scores.items():
            hybrid_score = (
                scores['rule_score'] * self.rule_weight +
                scores['ml_score'] * self.ml_weight
            )
            
            rec = scores['resource_data'].copy()
            rec['score'] = hybrid_score
            rec['rule_score'] = scores['rule_score']
            rec['ml_score'] = scores['ml_score']
            rec['method'] = 'Hybrid'
            rec['explanation'] = (
                f"{rec['explanation']} | "
                f"Hybrid Score: {hybrid_score:.3f} "
                f"(Rule: {scores['rule_score']:.3f}, ML: {scores['ml_score']:.3f})"
            )
            
            final_recommendations.append(rec)
        
        # Sort by hybrid score
        final_recommendations.sort(key=lambda x: x['score'], reverse=True)
        
        return final_recommendations[:top_k]


class RecommendationEngine:
    """
    Main recommendation engine with multiple strategies
    """
    
    def __init__(self, data_path: str = None):
        self.data_path = data_path
        self.data = None
        
        # Initialize all recommenders
        self.recommenders = {
            'rule_based': RuleBasedRecommender(),
            'ml_based': MLBasedRecommender(),
            'hybrid': HybridRecommender()
        }
    
    def load_data(self, filepath: str = None):
        """Load engineered data"""
        if filepath:
            self.data_path = filepath
        
        print(f"📥 Loading data from: {self.data_path}")
        self.data = pd.read_csv(self.data_path)
        print(f"✅ Loaded {len(self.data)} records with {len(self.data.columns)} features")
    
    def get_recommendations(self, request_id: str, method: str = 'hybrid', 
                           top_k: int = 5) -> List[Dict]:
        """
        Get recommendations for a specific request
        
        Args:
            request_id: ID of the request
            method: 'rule_based', 'ml_based', or 'hybrid'
            top_k: Number of recommendations
            
        Returns:
            List of recommendations
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Find the request
        request = self.data[self.data['request_id'] == request_id]
        
        if len(request) == 0:
            raise ValueError(f"Request {request_id} not found")
        
        request_data = request.iloc[0].to_dict()
        
        # Get all other records as potential resources
        resources = self.data[self.data['request_id'] != request_id]
        
        # Get recommender
        recommender = self.recommenders.get(method)
        
        if not recommender:
            raise ValueError(f"Unknown method: {method}. Use 'rule_based', 'ml_based', or 'hybrid'")
        
        # Generate recommendations
        recommendations = recommender.recommend(request_data, resources, top_k)
        
        return recommendations
    
    def compare_methods(self, request_id: str, top_k: int = 5) -> Dict[str, List[Dict]]:
        """
        Compare all recommendation methods for a request
        """
        results = {}
        
        for method in ['rule_based', 'ml_based', 'hybrid']:
            results[method] = self.get_recommendations(request_id, method, top_k)
        
        return results
    
    def print_recommendations(self, request_id: str, method: str = 'hybrid', top_k: int = 5):
        """
        Print formatted recommendations
        """
        recommendations = self.get_recommendations(request_id, method, top_k)
        output = format_recommendation_output(request_id, recommendations)
        print(output)


# Main execution
if __name__ == "__main__":
    print("="*80)
    print("🎯 DISASTER RELIEF RECOMMENDATION ENGINE")
    print("="*80)
    
    # Initialize engine
    engine = RecommendationEngine()
    
    # Load data
    engine.load_data('data/processed/disaster_data_engineered.csv')
    
    # Test recommendations
    print("\n" + "="*80)
    print("🧪 TESTING RECOMMENDATIONS")
    print("="*80)
    
    test_requests = ['REQ_0001', 'REQ_0010', 'REQ_0025']
    
    for request_id in test_requests:
        print(f"\n{'='*80}")
        print(f"Testing request: {request_id}")
        print(f"{'='*80}")
        
        # Get request details
        request_data = engine.data[engine.data['request_id'] == request_id].iloc[0]
        print(f"\n📋 Request Details:")
        print(f"   Location: {request_data['location']}")
        print(f"   Need: {request_data['need_type']}")
        print(f"   Urgency: {request_data['urgency_level']}/5")
        print(f"   Sentiment: {request_data['sentiment_score']:.3f}")
        
        # Compare all methods
        results = engine.compare_methods(request_id, top_k=3)
        
        for method, recs in results.items():
            print(f"\n🔹 {method.upper().replace('_', ' ')} - Top 3:")
            for i, rec in enumerate(recs, 1):
                print(f"   {i}. {rec['resource_type']} in {rec['location']} "
                      f"(Score: {rec['score']:.3f}, Distance: {rec['distance']:.1f}km)")
    
    print("\n" + "="*80)
    print("✅ Phase 2 - Part 2 Complete: Recommendation Engine Ready!")
    print("="*80)
