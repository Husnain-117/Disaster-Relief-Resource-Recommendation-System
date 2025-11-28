"""
Disaster Relief Resource Recommendation System
Standalone Interactive Dashboard - Streamlit Application
All components included in single file for maximum portability
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ========================== UTILITY FUNCTIONS ==========================

class LocationUtils:
    """Handle location-based calculations"""
    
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
        return LocationUtils.CITY_COORDINATES.get(city, (0, 0))
    
    @staticmethod
    def haversine_distance(coord1: Tuple[float, float], coord2: Tuple[float, float]) -> float:
        lat1, lon1 = coord1
        lat2, lon2 = coord2
        R = 6371.0
        lat1_rad, lat2_rad = np.radians(lat1), np.radians(lat2)
        delta_lat = np.radians(lat2 - lat1)
        delta_lon = np.radians(lon2 - lon1)
        a = np.sin(delta_lat / 2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        return R * c
    
    @staticmethod
    def calculate_proximity_score(distance_km: float) -> float:
        return 1.0 / (1.0 + distance_km / 100)

# ========================== RECOMMENDER CLASSES ==========================

class RuleBasedRecommender:
    """Rule-based recommendation system"""
    
    def __init__(self):
        self.name = "Rule-Based"
        self.weights = {'urgency': 0.35, 'proximity': 0.25, 'resource_match': 0.30, 'temporal': 0.10}
    
    def recommend(self, request: Dict, resources: pd.DataFrame, top_k: int = 5) -> List[Dict]:
        recommendations = []
        
        for idx, resource in resources.iterrows():
            # Calculate scores
            urgency_score = request['urgency_level'] * (1.0 - request['sentiment_score'] * 0.5) / 10.0
            
            req_coords = LocationUtils.get_coordinates(request['location'])
            res_coords = LocationUtils.get_coordinates(resource['location'])
            distance = LocationUtils.haversine_distance(req_coords, res_coords)
            proximity_score = LocationUtils.calculate_proximity_score(distance)
            
            type_match = 1.0 if request['need_type'] == resource['available_resources'] else 0.3
            capacity_score = min(resource['resource_capacity'] / 300, 1.0)
            resource_score = type_match * 0.7 + capacity_score * 0.3
            
            temporal_score = 0.8  # Simplified
            
            final_score = (
                urgency_score * self.weights['urgency'] +
                proximity_score * self.weights['proximity'] +
                resource_score * self.weights['resource_match'] +
                temporal_score * self.weights['temporal']
            )
            
            match_type = "Perfect" if request['need_type'] == resource['available_resources'] else "Partial"
            
            recommendations.append({
                'resource_id': resource['request_id'],
                'resource_type': resource['available_resources'],
                'capacity': resource['resource_capacity'],
                'location': resource['location'],
                'score': final_score,
                'distance': distance,
                'explanation': f"{match_type} match | Distance: {distance:.1f}km | Capacity: {resource['resource_capacity']} units",
                'method': 'Rule-Based'
            })
        
        return sorted(recommendations, key=lambda x: x['score'], reverse=True)[:top_k]

class MLBasedRecommender:
    """ML-based recommendation using cosine similarity"""
    
    def __init__(self):
        self.name = "ML-Based"
        self.scaler = StandardScaler()
    
    def recommend(self, request: Dict, resources: pd.DataFrame, top_k: int = 5) -> List[Dict]:
        features = ['urgency_level', 'resource_capacity', 'sentiment_score']
        
        req_features = np.array([[request.get(f, 0) for f in features]])
        res_features = resources[features].fillna(0).values
        
        all_features = np.vstack([req_features, res_features])
        scaled = self.scaler.fit_transform(all_features)
        
        req_scaled = scaled[0:1]
        res_scaled = scaled[1:]
        
        similarities = cosine_similarity(req_scaled, res_scaled).flatten()
        
        recommendations = []
        for idx, (res_idx, sim) in enumerate(zip(resources.index, similarities)):
            resource = resources.loc[res_idx]
            req_coords = LocationUtils.get_coordinates(request['location'])
            res_coords = LocationUtils.get_coordinates(resource['location'])
            distance = LocationUtils.haversine_distance(req_coords, res_coords)
            
            match_type = "Perfect" if request['need_type'] == resource['available_resources'] else "Partial"
            
            recommendations.append({
                'resource_id': resource['request_id'],
                'resource_type': resource['available_resources'],
                'capacity': resource['resource_capacity'],
                'location': resource['location'],
                'score': max(0, sim),
                'distance': distance,
                'explanation': f"{match_type} match | ML Similarity: {sim:.3f} | Distance: {distance:.1f}km",
                'method': 'ML-Based'
            })
        
        return sorted(recommendations, key=lambda x: x['score'], reverse=True)[:top_k]

class HybridRecommender:
    """Hybrid recommendation combining both approaches"""
    
    def __init__(self):
        self.name = "Hybrid"
        self.rule_based = RuleBasedRecommender()
        self.ml_based = MLBasedRecommender()
    
    def recommend(self, request: Dict, resources: pd.DataFrame, top_k: int = 5) -> List[Dict]:
        rule_recs = {r['resource_id']: r for r in self.rule_based.recommend(request, resources, top_k * 2)}
        ml_recs = {r['resource_id']: r for r in self.ml_based.recommend(request, resources, top_k * 2)}
        
        all_ids = set(rule_recs.keys()) | set(ml_recs.keys())
        
        recommendations = []
        for rid in all_ids:
            rule_score = rule_recs.get(rid, {}).get('score', 0)
            ml_score = ml_recs.get(rid, {}).get('score', 0)
            hybrid_score = rule_score * 0.6 + ml_score * 0.4
            
            base = rule_recs.get(rid) or ml_recs.get(rid)
            rec = base.copy()
            rec['score'] = hybrid_score
            rec['rule_score'] = rule_score
            rec['ml_score'] = ml_score
            rec['method'] = 'Hybrid'
            rec['explanation'] = f"{base['explanation']} | Hybrid: {hybrid_score:.3f}"
            recommendations.append(rec)
        
        return sorted(recommendations, key=lambda x: x['score'], reverse=True)[:top_k]

# ========================== STREAMLIT APP ==========================

st.set_page_config(
    page_title="🚁 Disaster Relief AI",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; font-weight: bold; color: #FF4B4B; text-align: center; }
    .metric-box { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                  padding: 1rem; border-radius: 10px; color: white; text-align: center; }
    .rec-card { background: #f8f9fa; padding: 1rem; border-radius: 8px; 
                border-left: 4px solid #FF4B4B; margin: 0.5rem 0; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    try:
        return pd.read_csv('data/processed/disaster_data_engineered.csv')
    except:
        try:
            return pd.read_csv('data/raw/disaster_data.csv')
        except:
            st.error("❌ Data not found! Please run preprocessing first.")
            return None

@st.cache_resource
def get_recommenders():
    return {
        'Rule-Based': RuleBasedRecommender(),
        'ML-Based': MLBasedRecommender(),
        'Hybrid': HybridRecommender()
    }

def main():
    # Header
    st.markdown('<p class="main-header">🚁 Disaster Relief AI System</p>', unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: gray;'>Intelligent Resource Matching for Emergency Response</p>", unsafe_allow_html=True)
    
    df = load_data()
    if df is None:
        return
    
    recommenders = get_recommenders()
    
    # Sidebar
    st.sidebar.title("🎯 Navigation")
    page = st.sidebar.radio("", ["🏠 Dashboard", "🔍 Get Recommendations", "📊 Analytics", "⚖️ Compare Models"])
    
    if page == "🏠 Dashboard":
        show_dashboard(df)
    elif page == "🔍 Get Recommendations":
        show_recommendations(df, recommenders)
    elif page == "📊 Analytics":
        show_analytics(df)
    else:
        show_comparison(df, recommenders)

def show_dashboard(df):
    st.header("📋 System Overview")
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Total Requests", len(df))
    with col2:
        critical = len(df[df['urgency_level'] >= 4])
        st.metric("🚨 Critical", critical, f"{critical/len(df)*100:.0f}%")
    with col3:
        st.metric("📍 Locations", df['location'].nunique())
    with col4:
        st.metric("📦 Avg Capacity", f"{df['resource_capacity'].mean():.0f}")
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Need Type Distribution")
        need_counts = df['need_type'].value_counts()
        st.bar_chart(need_counts)
    
    with col2:
        st.subheader("📍 Location Distribution")
        loc_counts = df['location'].value_counts()
        st.bar_chart(loc_counts)
    
    # Urgency analysis
    st.subheader("⚠️ Urgency Level Analysis")
    urgency_df = df.groupby(['location', 'urgency_level']).size().unstack(fill_value=0)
    st.dataframe(urgency_df, use_container_width=True)

def show_recommendations(df, recommenders):
    st.header("🔍 Live Recommendation Engine")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📝 Configure Request")
        
        request_id = st.selectbox("Select Request", df['request_id'].tolist())
        request = df[df['request_id'] == request_id].iloc[0]
        
        st.info(f"""
        **📍 Location:** {request['location']}  
        **🆘 Need:** {request['need_type']}  
        **⚠️ Urgency:** {request['urgency_level']}/5  
        **😔 Sentiment:** {request['sentiment_score']:.3f}
        """)
        
        method = st.selectbox("🤖 AI Method", ['Hybrid', 'Rule-Based', 'ML-Based'])
        top_k = st.slider("# Recommendations", 1, 10, 5)
        
        generate = st.button("🎯 Generate Recommendations", type="primary", use_container_width=True)
    
    with col2:
        st.subheader("📋 Results")
        
        if generate:
            with st.spinner("🔄 Processing..."):
                recommender = recommenders[method]
                resources = df[df['request_id'] != request_id]
                recs = recommender.recommend(request.to_dict(), resources, top_k)
                
                st.success(f"✅ Found {len(recs)} recommendations using **{method}**")
                
                for i, rec in enumerate(recs, 1):
                    score_color = "🟢" if rec['score'] > 0.5 else "🟡" if rec['score'] > 0.3 else "🔴"
                    
                    with st.container():
                        st.markdown(f"### {score_color} #{i} {rec['resource_type'].upper()} in {rec['location']}")
                        col_a, col_b, col_c = st.columns(3)
                        col_a.metric("Score", f"{rec['score']:.3f}")
                        col_b.metric("Distance", f"{rec['distance']:.1f} km")
                        col_c.metric("Capacity", f"{rec['capacity']} units")
                        st.caption(f"💡 {rec['explanation']}")
                        st.divider()
                
                # Score chart
                st.subheader("📊 Score Distribution")
                scores_df = pd.DataFrame({
                    'Resource': [f"#{i+1} {r['resource_type']}" for i, r in enumerate(recs)],
                    'Score': [r['score'] for r in recs]
                })
                st.bar_chart(scores_df.set_index('Resource'))
        else:
            st.info("👆 Configure parameters and click 'Generate Recommendations'")

def show_analytics(df):
    st.header("📊 Advanced Analytics")
    
    # Filters
    st.sidebar.markdown("### 🔍 Filters")
    locations = st.sidebar.multiselect("Locations", df['location'].unique(), df['location'].unique())
    needs = st.sidebar.multiselect("Need Types", df['need_type'].unique(), df['need_type'].unique())
    
    filtered = df[df['location'].isin(locations) & df['need_type'].isin(needs)]
    st.info(f"📊 Showing {len(filtered)} of {len(df)} records")
    
    # Cross-tab analysis
    st.subheader("🔥 Need vs Resource Matrix")
    matrix = pd.crosstab(filtered['need_type'], filtered['available_resources'])
    st.dataframe(matrix, use_container_width=True)
    
    # Urgency by location
    st.subheader("📍 Average Urgency by Location")
    urgency_loc = filtered.groupby('location')['urgency_level'].mean().sort_values(ascending=False)
    st.bar_chart(urgency_loc)
    
    # Sentiment distribution
    st.subheader("😊 Sentiment Analysis")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Average Sentiment", f"{filtered['sentiment_score'].mean():.3f}")
    with col2:
        neg = len(filtered[filtered['sentiment_score'] < 0])
        st.metric("Negative Sentiment", f"{neg} ({neg/len(filtered)*100:.0f}%)")
    
    # Data table
    st.subheader("📋 Raw Data")
    st.dataframe(filtered[['request_id', 'location', 'need_type', 'urgency_level', 
                          'available_resources', 'resource_capacity', 'sentiment_score']], 
                use_container_width=True)

def show_comparison(df, recommenders):
    st.header("⚖️ Model Comparison")
    
    request_id = st.selectbox("Select Request to Test", df['request_id'].tolist())
    request = df[df['request_id'] == request_id].iloc[0]
    resources = df[df['request_id'] != request_id]
    
    st.info(f"**Testing:** {request_id} | {request['need_type']} in {request['location']} | Urgency: {request['urgency_level']}")
    
    if st.button("🔍 Compare All Methods", type="primary"):
        cols = st.columns(3)
        
        for col, (name, rec) in zip(cols, recommenders.items()):
            with col:
                st.subheader(f"🤖 {name}")
                recs = rec.recommend(request.to_dict(), resources, 5)
                
                for i, r in enumerate(recs[:3], 1):
                    st.markdown(f"""
                    **{i}. {r['resource_type']}** ({r['location']})  
                    Score: `{r['score']:.3f}` | {r['distance']:.0f}km
                    """)
                
                avg_score = np.mean([r['score'] for r in recs])
                st.metric("Avg Score", f"{avg_score:.3f}")

if __name__ == "__main__":
    main()
