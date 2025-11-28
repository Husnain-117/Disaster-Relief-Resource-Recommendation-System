"""
Data Preprocessing & Feature Engineering Pipeline
Production-grade data transformation
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

from utils import LocationUtils, TemporalUtils, ScoringUtils, DataValidator


class DisasterDataPreprocessor:
    """
    Professional data preprocessing pipeline for disaster relief data
    Handles feature engineering, encoding, and transformation
    """
    
    def __init__(self, reference_time: pd.Timestamp = None):
        """
        Initialize preprocessor
        
        Args:
            reference_time: Reference time for calculating request age (default: now)
        """
        self.reference_time = reference_time or pd.Timestamp.now()
        self.feature_names = []
        self.label_encoders = {}
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load and validate raw data"""
        print("📥 Loading data...")
        df = pd.read_csv(filepath)
        
        # Convert timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        print(f"✅ Loaded {len(df)} records")
        return df
    
    def validate_data(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate data quality
        
        Returns:
            (is_valid, error_messages)
        """
        errors = []
        
        # Check required columns
        required_cols = ['request_id', 'location', 'need_type', 'urgency_level',
                        'available_resources', 'resource_capacity', 'timestamp', 'sentiment_score']
        
        for col in required_cols:
            if col not in df.columns:
                errors.append(f"Missing required column: {col}")
        
        if errors:
            return False, errors
        
        # Validate data ranges
        invalid_urgency = df[~df['urgency_level'].apply(DataValidator.validate_urgency_level)]
        if len(invalid_urgency) > 0:
            errors.append(f"Found {len(invalid_urgency)} records with invalid urgency levels")
        
        invalid_sentiment = df[~df['sentiment_score'].apply(DataValidator.validate_sentiment_score)]
        if len(invalid_sentiment) > 0:
            errors.append(f"Found {len(invalid_sentiment)} records with invalid sentiment scores")
        
        return len(errors) == 0, errors
    
    def engineer_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract and engineer time-based features
        """
        print("\n⏰ Engineering temporal features...")
        
        # Basic time components
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Calculate request age in hours
        df['request_age_hours'] = df['timestamp'].apply(
            lambda x: TemporalUtils.calculate_age_hours(x, self.reference_time)
        )
        
        # Temporal decay factor
        df['temporal_decay'] = df['request_age_hours'].apply(
            TemporalUtils.temporal_decay
        )
        
        # Peak hour indicator
        df['is_peak_hour'] = df['hour'].apply(TemporalUtils.is_peak_hour).astype(int)
        
        print(f"   ✅ Created 7 temporal features")
        return df
    
    def engineer_urgency_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create urgency-based composite features
        """
        print("\n🚨 Engineering urgency features...")
        
        # Urgency-weighted score (urgency × sentiment adjustment)
        df['urgency_weighted_score'] = df.apply(
            lambda row: ScoringUtils.urgency_weighted_score(
                row['urgency_level'], 
                row['sentiment_score']
            ), axis=1
        )
        
        # Normalize urgency to [0, 1]
        df['urgency_normalized'] = (df['urgency_level'] - 1) / 4
        
        # Critical urgency flag
        df['is_critical'] = (df['urgency_level'] >= 4).astype(int)
        
        # High distress indicator (negative sentiment + high urgency)
        df['high_distress'] = (
            (df['sentiment_score'] < -0.5) & 
            (df['urgency_level'] >= 4)
        ).astype(int)
        
        print(f"   ✅ Created 4 urgency features")
        return df
    
    def engineer_sentiment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create sentiment-based features
        """
        print("\n😊 Engineering sentiment features...")
        
        # Sentiment category
        df['sentiment_category'] = pd.cut(
            df['sentiment_score'],
            bins=[-1, -0.5, 0, 0.5, 1],
            labels=['very_negative', 'negative', 'positive', 'very_positive']
        )
        
        # Sentiment polarity (binary)
        df['sentiment_polarity'] = (df['sentiment_score'] >= 0).astype(int)
        
        # Absolute sentiment strength
        df['sentiment_strength'] = df['sentiment_score'].abs()
        
        print(f"   ✅ Created 3 sentiment features")
        return df
    
    def engineer_location_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create location-based features including distance calculations
        """
        print("\n📍 Engineering location features...")
        
        # Add coordinates
        df['request_lat'] = df['location'].apply(
            lambda x: LocationUtils.get_coordinates(x)[0]
        )
        df['request_lon'] = df['location'].apply(
            lambda x: LocationUtils.get_coordinates(x)[1]
        )
        
        # Location encoding (frequency-based)
        location_freq = df['location'].value_counts()
        df['location_request_density'] = df['location'].map(location_freq)
        
        # Normalize density
        df['location_density_normalized'] = (
            df['location_request_density'] / df['location_request_density'].max()
        )
        
        print(f"   ✅ Created 4 location features")
        return df
    
    def engineer_resource_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create resource-related features
        """
        print("\n📦 Engineering resource features...")
        
        # Resource type match (binary)
        df['resource_type_match'] = (
            df['need_type'] == df['available_resources']
        ).astype(int)
        
        # Resource capacity normalized
        df['capacity_normalized'] = (
            df['resource_capacity'] / df['resource_capacity'].max()
        )
        
        # Capacity category
        df['capacity_category'] = pd.cut(
            df['resource_capacity'],
            bins=[0, 100, 250, 400, 1000],
            labels=['low', 'medium', 'high', 'very_high']
        )
        
        # Resource adequacy score (capacity × match)
        df['resource_adequacy'] = (
            df['capacity_normalized'] * (df['resource_type_match'] * 0.7 + 0.3)
        )
        
        print(f"   ✅ Created 4 resource features")
        return df
    
    def engineer_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction/composite features
        """
        print("\n🔗 Engineering interaction features...")
        
        # Urgency × Capacity
        df['urgency_capacity_interaction'] = (
            df['urgency_normalized'] * df['capacity_normalized']
        )
        
        # Urgency × Temporal Decay (time-sensitive urgency)
        df['time_sensitive_urgency'] = (
            df['urgency_weighted_score'] * df['temporal_decay']
        )
        
        # Location Density × Urgency (hotspot urgency)
        df['hotspot_urgency'] = (
            df['location_density_normalized'] * df['urgency_normalized']
        )
        
        # Perfect match score (type match + high capacity + high urgency)
        df['perfect_match_score'] = (
            df['resource_type_match'] * 
            df['capacity_normalized'] * 
            df['urgency_normalized']
        )
        
        print(f"   ✅ Created 4 interaction features")
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical variables
        """
        print("\n🏷️ Encoding categorical features...")
        
        # Label encoding for tree-based models
        categorical_cols = ['location', 'need_type', 'available_resources']
        
        for col in categorical_cols:
            df[f'{col}_encoded'] = pd.Categorical(df[col]).codes
            self.label_encoders[col] = pd.Categorical(df[col]).categories
        
        # One-hot encoding for specific features
        need_type_dummies = pd.get_dummies(df['need_type'], prefix='need')
        resource_dummies = pd.get_dummies(df['available_resources'], prefix='resource')
        
        df = pd.concat([df, need_type_dummies, resource_dummies], axis=1)
        
        print(f"   ✅ Encoded categorical features")
        return df
    
    def create_aggregated_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create aggregated statistics features
        """
        print("\n📊 Creating aggregated features...")
        
        # Group-based statistics
        # Average urgency by location
        location_avg_urgency = df.groupby('location')['urgency_level'].mean()
        df['location_avg_urgency'] = df['location'].map(location_avg_urgency)
        
        # Average capacity by resource type
        resource_avg_capacity = df.groupby('available_resources')['resource_capacity'].mean()
        df['resource_avg_capacity'] = df['available_resources'].map(resource_avg_capacity)
        
        # Request count by need type
        need_type_count = df.groupby('need_type').size()
        df['need_type_frequency'] = df['need_type'].map(need_type_count)
        
        print(f"   ✅ Created 3 aggregated features")
        return df
    
    def run_feature_engineering_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Execute complete feature engineering pipeline
        """
        print("\n" + "="*80)
        print("🔧 FEATURE ENGINEERING PIPELINE")
        print("="*80)
        
        # Validate data
        is_valid, errors = self.validate_data(df)
        if not is_valid:
            print("❌ Data validation failed:")
            for error in errors:
                print(f"   - {error}")
            return df
        
        print("✅ Data validation passed")
        
        # Apply all feature engineering steps
        df = self.engineer_temporal_features(df)
        df = self.engineer_urgency_features(df)
        df = self.engineer_sentiment_features(df)
        df = self.engineer_location_features(df)
        df = self.engineer_resource_features(df)
        df = self.engineer_interaction_features(df)
        df = self.encode_categorical_features(df)
        df = self.create_aggregated_features(df)
        
        # Store feature names
        self.feature_names = [col for col in df.columns if col not in 
                             ['request_id', 'timestamp', 'sentiment_category', 'capacity_category']]
        
        print("\n" + "="*80)
        print(f"✅ FEATURE ENGINEERING COMPLETE")
        print(f"   Original features: 8")
        print(f"   Total features: {len(df.columns)}")
        print(f"   New features created: {len(df.columns) - 8}")
        print("="*80)
        
        return df
    
    def get_feature_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate feature summary statistics
        """
        numerical_features = df.select_dtypes(include=[np.number]).columns
        
        summary = pd.DataFrame({
            'Feature': numerical_features,
            'Mean': df[numerical_features].mean().values,
            'Std': df[numerical_features].std().values,
            'Min': df[numerical_features].min().values,
            'Max': df[numerical_features].max().values,
            'Missing': df[numerical_features].isnull().sum().values
        })
        
        return summary.round(3)


# Main execution
if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = DisasterDataPreprocessor()
    
    # Load data
    df = preprocessor.load_data('data/raw/disaster_data.csv')
    
    # Run feature engineering
    df_engineered = preprocessor.run_feature_engineering_pipeline(df)
    
    # Get feature summary
    print("\n📊 FEATURE SUMMARY:")
    print("-" * 80)
    summary = preprocessor.get_feature_summary(df_engineered)
    print(summary.head(20))
    
    # Save engineered features
    output_path = 'data/processed/disaster_data_engineered.csv'
    df_engineered.to_csv(output_path, index=False)
    print(f"\n💾 Engineered data saved to: {output_path}")
    
    # Save feature list
    feature_list_path = 'data/processed/feature_list.txt'
    with open(feature_list_path, 'w') as f:
        f.write("ENGINEERED FEATURES\n")
        f.write("="*80 + "\n\n")
        for i, feature in enumerate(preprocessor.feature_names, 1):
            f.write(f"{i}. {feature}\n")
    
    print(f"📝 Feature list saved to: {feature_list_path}")
    print("\n✅ Phase 2 - Part 1 Complete: Feature Engineering Done!")
