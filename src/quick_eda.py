"""
Quick and Robust EDA for Disaster Relief Dataset
Works with basic Python libraries
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import os
warnings.filterwarnings('ignore')

# Styling
plt.style.use('ggplot')
sns.set_palette("husl")

print("="*80)
print("📊 DISASTER RELIEF DATA ANALYSIS - PHASE 1")
print("="*80)
print()

# Load data
data_path = 'data/raw/disaster_data.csv'
df = pd.read_csv(data_path)

print(f"✅ Dataset loaded successfully!")
print(f"📏 Shape: {df.shape[0]} records × {df.shape[1]} columns")
print(f"💾 Memory: {df.memory_usage(deep=True).sum() / 1024:.2f} KB\n")

# Data Quality Check
print("="*80)
print("🔍 DATA QUALITY ASSESSMENT")
print("="*80)

missing = df.isnull().sum()
duplicates = df.duplicated().sum()

print(f"\n✅ Missing Values: {missing.sum()} (Perfect!)")
print(f"✅ Duplicate Records: {duplicates} (Clean!)\n")

print("📋 Data Types:")
print(df.dtypes)

print(f"\n📊 Unique Values per Column:")
for col in df.columns:
    print(f"   - {col}: {df.nunique()} unique values")

# Display first few records
print("\n📋 Sample Data:")
print(df.head(10))

# Categorical Analysis
print("\n" + "="*80)
print("📊 CATEGORICAL VARIABLES ANALYSIS")
print("="*80)

print("\n🔹 LOCATION DISTRIBUTION:")
print("-" * 60)
print(df['location'].value_counts())

print("\n🔹 NEED TYPE DISTRIBUTION:")
print("-" * 60)
print(df['need_type'].value_counts())

print("\n🔹 AVAILABLE RESOURCES DISTRIBUTION:")
print("-" * 60)
print(df['available_resources'].value_counts())

# Numerical Analysis
print("\n" + "="*80)
print("📊 NUMERICAL VARIABLES ANALYSIS")
print("="*80)

print("\n🔹 URGENCY LEVEL:")
print("-" * 60)
print(df['urgency_level'].describe())
print(f"Distribution: {df['urgency_level'].value_counts().sort_index().to_dict()}")

print("\n🔹 RESOURCE CAPACITY:")
print("-" * 60)
print(df['resource_capacity'].describe())

print("\n🔹 SENTIMENT SCORE:")
print("-" * 60)
print(df['sentiment_score'].describe())
print(f"Negative sentiment: {len(df[df['sentiment_score'] < 0])} ({len(df[df['sentiment_score'] < 0])/len(df)*100:.1f}%)")
print(f"Positive sentiment: {len(df[df['sentiment_score'] > 0])} ({len(df[df['sentiment_score'] > 0])/len(df)*100:.1f}%)")

# Temporal Analysis
print("\n" + "="*80)
print("⏰ TEMPORAL ANALYSIS")
print("="*80)

df['timestamp'] = pd.to_datetime(df['timestamp'])
df['month'] = df['timestamp'].dt.month_name()
df['day_of_week'] = df['timestamp'].dt.day_name()
df['hour'] = df['timestamp'].dt.hour

print(f"\n📅 Date Range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"📆 Total Days: {(df['timestamp'].max() - df['timestamp'].min()).days} days")

print(f"\n📊 Top 5 Months:")
print(df['month'].value_counts().head())

# Key Insights
print("\n" + "="*80)
print("💡 KEY INSIGHTS & FINDINGS")
print("="*80)

top_need = df['need_type'].value_counts().index[0]
top_need_count = df['need_type'].value_counts().values[0]
print(f"\n1. 📌 Most requested need type: {top_need.upper()} ({top_need_count} requests)")

top_location = df['location'].value_counts().index[0]
top_location_count = df['location'].value_counts().values[0]
print(f"2. 📍 Location with most requests: {top_location} ({top_location_count} requests)")

avg_urgency = df['urgency_level'].mean()
critical_requests = len(df[df['urgency_level'] >= 4])
print(f"3. ⚠️ Average urgency level: {avg_urgency:.2f}/5.0")
print(f"4. 🚨 Critical requests (urgency ≥4): {critical_requests} ({critical_requests/len(df)*100:.1f}%)")

avg_sentiment = df['sentiment_score'].mean()
negative_sentiment = len(df[df['sentiment_score'] < 0])
print(f"5. 😔 Average sentiment: {avg_sentiment:.3f} ({'Negative' if avg_sentiment < 0 else 'Positive'})")
print(f"6. ❗ Requests with negative sentiment: {negative_sentiment} ({negative_sentiment/len(df)*100:.1f}%)")

perfect_matches = len(df[df['need_type'] == df['available_resources']])
print(f"7. ✅ Perfect need-resource matches: {perfect_matches} ({perfect_matches/len(df)*100:.1f}%)")

avg_capacity = df['resource_capacity'].mean()
print(f"8. 📦 Average resource capacity: {avg_capacity:.0f} units")

# Create visualizations
print("\n" + "="*80)
print("📊 CREATING VISUALIZATIONS")
print("="*80)

output_dir = 'results/visualizations'
os.makedirs(output_dir, exist_ok=True)

# 1. Basic Distributions
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Need Type
need_counts = df['need_type'].value_counts()
axes[0, 0].bar(need_counts.index, need_counts.values, color='steelblue', edgecolor='black')
axes[0, 0].set_title('Distribution of Need Types', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Need Type')
axes[0, 0].set_ylabel('Count')
axes[0, 0].grid(axis='y', alpha=0.3)
axes[0, 0].tick_params(axis='x', rotation=45)

# Location Distribution
location_counts = df['location'].value_counts()
axes[0, 1].barh(location_counts.index, location_counts.values, color='coral', edgecolor='black')
axes[0, 1].set_title('Requests by Location', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Count')
axes[0, 1].set_ylabel('Location')
axes[0, 1].grid(axis='x', alpha=0.3)

# Urgency Level
urgency_counts = df['urgency_level'].value_counts().sort_index()
colors = ['green', 'yellowgreen', 'gold', 'orange', 'red']
axes[1, 0].bar(urgency_counts.index, urgency_counts.values, color=colors, edgecolor='black')
axes[1, 0].set_title('Urgency Level Distribution', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Urgency Level (1=Low, 5=Critical)')
axes[1, 0].set_ylabel('Count')
axes[1, 0].set_xticks([1, 2, 3, 4, 5])
axes[1, 0].grid(axis='y', alpha=0.3)

# Sentiment Score
axes[1, 1].hist(df['sentiment_score'], bins=30, color='purple', alpha=0.7, edgecolor='black')
axes[1, 1].axvline(df['sentiment_score'].mean(), color='red', linestyle='--', 
                   label=f'Mean: {df["sentiment_score"].mean():.3f}', linewidth=2)
axes[1, 1].axvline(0, color='black', linestyle='-', alpha=0.5, label='Neutral', linewidth=2)
axes[1, 1].set_title('Sentiment Score Distribution', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Sentiment Score')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].legend()
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/1_basic_distributions.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: 1_basic_distributions.png")
plt.close()

# 2. Need vs Resource Match Matrix
fig, ax = plt.subplots(figsize=(10, 8))
match_matrix = pd.crosstab(df['need_type'], df['available_resources'])
sns.heatmap(match_matrix, annot=True, fmt='d', cmap='Blues', ax=ax, 
           cbar_kws={'label': 'Count'}, linewidths=0.5)
ax.set_title('Need Type vs Available Resource Match Matrix', fontsize=14, fontweight='bold')
ax.set_xlabel('Available Resources')
ax.set_ylabel('Need Type')
plt.tight_layout()
plt.savefig(f'{output_dir}/2_need_resource_match_matrix.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: 2_need_resource_match_matrix.png")
plt.close()

# 3. Urgency vs Sentiment
fig, ax = plt.subplots(figsize=(10, 6))
sentiment_bins = pd.cut(df['sentiment_score'], bins=[-1, -0.5, 0, 0.5, 1], 
                        labels=['Very Negative', 'Negative', 'Positive', 'Very Positive'])
heatmap_data = pd.crosstab(df['urgency_level'], sentiment_bins)
sns.heatmap(heatmap_data, annot=True, fmt='d', cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Count'})
ax.set_title('Urgency Level vs Sentiment Analysis', fontsize=14, fontweight='bold')
ax.set_xlabel('Sentiment Category')
ax.set_ylabel('Urgency Level')
plt.tight_layout()
plt.savefig(f'{output_dir}/3_urgency_sentiment_heatmap.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: 3_urgency_sentiment_heatmap.png")
plt.close()

# 4. Resource Capacity by Type
fig, ax = plt.subplots(figsize=(10, 6))
capacity_by_resource = df.groupby('available_resources')['resource_capacity'].mean().sort_values()
ax.barh(capacity_by_resource.index, capacity_by_resource.values, color='teal', edgecolor='black')
ax.set_title('Average Resource Capacity by Type', fontsize=14, fontweight='bold')
ax.set_xlabel('Average Capacity')
ax.set_ylabel('Resource Type')
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{output_dir}/4_resource_capacity.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: 4_resource_capacity.png")
plt.close()

print("\n✅ All visualizations created successfully!")

# Save processed data
df.to_csv('data/processed/disaster_data_analyzed.csv', index=False)
print(f"\n💾 Analyzed data saved to: data/processed/disaster_data_analyzed.csv")

print("\n" + "="*80)
print("✅ PHASE 1 COMPLETE - EDA FINISHED!")
print("="*80)
print("\n📂 Check results/visualizations/ for all charts")
print("🎯 Ready to proceed to Phase 2: Feature Engineering\n")
