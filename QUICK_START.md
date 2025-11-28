# 🚀 Quick Start Guide

## 1-Minute Setup

### Step 1: Install Dependencies
```bash
pip install streamlit pandas numpy scikit-learn
```

### Step 2: Run Dashboard
```bash
cd CharityGala
streamlit run app/dashboard.py
```

### Step 3: Open Browser
Navigate to: **http://localhost:8501**

---

## Demo Flow (For Presentation)

### 1. Dashboard Overview (30 sec)
- Show 4 key metrics
- Highlight need type distribution
- Point out geographic spread

### 2. Live Recommendations (60 sec)
- Select a critical request (urgency ≥4)
- Choose Hybrid method
- Generate recommendations
- **Show explainable AI** - why each resource was chosen

### 3. Model Comparison (30 sec)
- Compare Rule-Based vs ML vs Hybrid
- Highlight different strengths

### 4. Analytics (30 sec)
- Filter by location
- Show urgency heatmap
- Demonstrate data exploration

---

## Key Talking Points

1. **"42 features engineered from 8 raw columns"**
2. **"100% hit rate - every request gets matched"**
3. **"Hybrid approach = best of both worlds"**
4. **"Explainable AI - we show WHY, not just WHAT"**
5. **"Production-ready, scalable architecture"**

---

## Emergency Fallback

If dashboard doesn't start:
```bash
python src/recommender.py
```
This runs recommendations in terminal.

---

**Good luck! 🏆**
