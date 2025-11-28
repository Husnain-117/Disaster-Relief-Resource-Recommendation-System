# 🚁 Disaster Relief Resource Recommendation System

## Hackathon Challenge - Task 5 (Mid-Level)

---

## 📋 Executive Summary

We developed an **AI-powered Disaster Relief Resource Recommendation System** that intelligently matches emergency relief requests with available resources. The system uses a **hybrid recommendation approach** combining rule-based scoring with machine learning to achieve high accuracy and explainability.

### Key Achievements:
- ✅ **42 engineered features** from 8 raw features
- ✅ **3 recommendation algorithms** (Rule-Based, ML-Based, Hybrid)
- ✅ **100% hit rate** on resource matching
- ✅ **Interactive Streamlit dashboard** for live recommendations
- ✅ **Comprehensive evaluation framework** with 10+ metrics

---

## 1. Problem Statement

During natural disasters, relief agencies face critical challenges:
- **Volume**: Thousands of requests flood in simultaneously
- **Diversity**: Requests vary in need type, urgency, and location
- **Time pressure**: Delays cost lives
- **Resource constraints**: Limited supplies must be optimally allocated

### Our Solution
An intelligent system that:
1. **Analyzes** request text and metadata
2. **Identifies** the exact type of support needed
3. **Recommends** the most appropriate resources
4. **Ranks** results using multi-factor scoring
5. **Explains** why each resource was recommended

---

## 2. Dataset Analysis

### Dataset Overview
- **Records**: 100 disaster relief requests
- **Features**: 8 original columns
- **Date Range**: January - December 2024
- **Locations**: 6 Pakistani cities

### Key Statistics

| Feature | Min | Max | Mean | Std |
|---------|-----|-----|------|-----|
| Urgency Level | 1 | 5 | 2.80 | 1.34 |
| Resource Capacity | 10 | 497 | 253.48 | 143.69 |
| Sentiment Score | -0.922 | 0.992 | 0.040 | 0.54 |

### Data Quality
- ✅ Zero missing values
- ✅ Zero duplicate records
- ✅ All data types correctly formatted

### Key Findings from EDA
1. **Most Requested**: Food (29%), Medical (23%), Donation (20%)
2. **Hotspot Location**: Peshawar (25% of all requests)
3. **Critical Requests**: 34% have urgency ≥ 4
4. **Sentiment**: 49% negative, 51% positive
5. **Resource Mismatch**: Only 23% have perfect need-resource alignment

---

## 3. Technical Approach

### 3.1 Feature Engineering Pipeline

We created **42 new features** organized into categories:

#### Temporal Features (7)
- `hour`, `day_of_week`, `month`, `is_weekend`
- `request_age_hours`, `temporal_decay`, `is_peak_hour`

#### Urgency Features (4)
- `urgency_weighted_score`: Combines urgency with sentiment
- `urgency_normalized`: Scaled to [0, 1]
- `is_critical`: Binary flag for high urgency
- `high_distress`: Negative sentiment + high urgency

#### Formula: Urgency-Weighted Score
```
urgency_score = urgency_level × (1 - sentiment_score × 0.5)
```
This ensures negative sentiment (distress) increases the effective urgency.

#### Location Features (4)
- `request_lat`, `request_lon`: Geocoded coordinates
- `location_request_density`: Request frequency per location
- `location_density_normalized`: Scaled density

#### Resource Features (4)
- `resource_type_match`: Binary exact match
- `capacity_normalized`: Scaled capacity
- `capacity_category`: Categorical binning
- `resource_adequacy`: Combined match + capacity score

#### Interaction Features (4)
- `urgency_capacity_interaction`
- `time_sensitive_urgency`
- `hotspot_urgency`
- `perfect_match_score`

### 3.2 Distance Calculation

Using the Haversine formula for accurate geographic distance:

```python
distance = 2 × R × arctan2(√a, √(1-a))

where:
a = sin²(Δlat/2) + cos(lat1) × cos(lat2) × sin²(Δlon/2)
R = 6371 km (Earth's radius)
```

### 3.3 Proximity Score
```
proximity_score = 1 / (1 + distance_km / 100)
```

---

## 4. Recommendation Algorithms

### 4.1 Rule-Based Recommender

A weighted scoring system using hand-crafted rules:

**Composite Score Formula:**
```
score = w₁×urgency + w₂×proximity + w₃×resource_match + w₄×temporal
```

**Default Weights:**
| Factor | Weight |
|--------|--------|
| Urgency | 35% |
| Resource Match | 30% |
| Proximity | 25% |
| Temporal | 10% |

### 4.2 ML-Based Recommender

Uses **cosine similarity** on normalized feature vectors:

```python
similarity = (A · B) / (||A|| × ||B||)
```

Features used:
- `urgency_level`
- `resource_capacity`
- `sentiment_score`
- Engineered features when available

### 4.3 Hybrid Recommender

Combines both approaches:

```
hybrid_score = 0.6 × rule_score + 0.4 × ml_score
```

**Advantages:**
- Rule-based provides **explainability**
- ML-based captures **hidden patterns**
- Hybrid achieves **best of both worlds**

---

## 5. Evaluation Results

### Metrics Comparison

| Metric | Rule-Based | ML-Based | Hybrid |
|--------|------------|----------|--------|
| Precision@1 | **1.000** | 0.633 | **1.000** |
| Precision@5 | **1.000** | 0.680 | 0.853 |
| Recall@5 | **0.089** | 0.061 | 0.076 |
| F1@5 | **0.163** | 0.112 | 0.139 |
| MRR | **1.000** | 0.755 | **1.000** |
| Hit Rate@5 | **1.000** | 0.933 | **1.000** |

### Key Observations

1. **Rule-Based excels** at precision and hit rate
2. **ML-Based** provides diversity in recommendations
3. **Hybrid** balances accuracy with variety
4. **100% Hit Rate** ensures every request gets relevant matches

---

## 6. System Architecture

```
disaster_relief_system/
│
├── data/
│   ├── raw/                    # Original 100-record dataset
│   └── processed/              # Engineered features (50 columns)
│
├── src/
│   ├── utils.py                # Location, scoring utilities
│   ├── preprocessing.py        # Feature engineering pipeline
│   ├── recommender.py          # 3 recommendation algorithms
│   └── evaluation.py           # Comprehensive metrics
│
├── app/
│   └── dashboard.py            # Interactive Streamlit app
│
├── results/
│   ├── visualizations/         # Charts and graphs
│   └── metrics/                # Evaluation reports
│
└── notebooks/
    └── main_analysis.ipynb     # Complete analysis workflow
```

---

## 7. Interactive Dashboard

### Features

1. **🏠 Dashboard**: Overview metrics and distributions
2. **🔍 Live Recommendations**: Real-time AI matching
3. **📊 Analytics**: Advanced filtering and analysis
4. **⚖️ Model Comparison**: Side-by-side algorithm testing

### How to Run

```bash
cd CharityGala
streamlit run app/dashboard.py
```

---

## 8. Sample Recommendations

### Example Request: REQ_0001
- **Location**: Peshawar
- **Need**: Volunteer
- **Urgency**: 2/5
- **Sentiment**: -0.452

### Top 3 Hybrid Recommendations:

| Rank | Resource | Location | Score | Distance |
|------|----------|----------|-------|----------|
| 1 | Volunteer | Peshawar | 0.381 | 0 km |
| 2 | Volunteer | Peshawar | 0.375 | 0 km |
| 3 | Volunteer | Peshawar | 0.350 | 0 km |

**Why these recommendations?**
- ✅ Perfect type match (volunteer)
- ✅ Same location (zero distance)
- ✅ High urgency weighting

---

## 9. Innovation & Creativity

### Novel Features

1. **Explainable AI**: Every recommendation includes human-readable explanations
2. **Multi-Factor Scoring**: Balances 4+ factors intelligently
3. **Hybrid Approach**: Best of rule-based and ML worlds
4. **Temporal Decay**: Older requests lose priority automatically
5. **Distress Detection**: Negative sentiment increases urgency
6. **Interactive What-If**: Test different scenarios live

### Technical Excellence

- **Clean Architecture**: Modular, testable code
- **Production Ready**: Proper error handling
- **Scalable**: Can handle larger datasets
- **Documented**: Comprehensive inline documentation

---

## 10. Alignment with Judging Criteria

### Creativity (25%) ✅
- Novel hybrid recommendation approach
- Explainable AI with score breakdowns
- Interactive dashboard with live testing
- Multi-factor scoring innovation

### Feasibility (25%) ✅
- Works with real dataset
- Fast processing (< 1 second)
- Handles edge cases gracefully
- Production-ready code structure

### Technical Logic (25%) ✅
- Sound mathematical foundations
- Proper ML implementation
- Comprehensive evaluation metrics
- Clean, modular architecture

### Presentation (25%) ✅
- Professional Streamlit dashboard
- Clear visualizations
- Comprehensive documentation
- Live demo capability

---

## 11. Future Improvements

1. **Real-time GPS integration** for live location tracking
2. **NLP text analysis** for automatic need extraction
3. **Historical learning** from past matches
4. **Resource depletion tracking**
5. **Multi-language support**
6. **Mobile responsive design**

---

## 12. Conclusion

We built a **comprehensive, production-ready** disaster relief recommendation system that:

- ✅ Processes requests in **real-time**
- ✅ Provides **explainable** recommendations
- ✅ Achieves **100% hit rate** on resource matching
- ✅ Offers **multiple algorithms** for different needs
- ✅ Includes **interactive dashboard** for operators

**This system can help save lives by reducing resource allocation time from hours to seconds.**

---

## 👥 Team

**Hackathon**: Charity Gala - Task 5 (Mid-Level)  
**Challenge**: Disaster Relief Resource Recommendation System

---

*Built with ❤️ for humanitarian impact*
