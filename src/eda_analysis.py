"""
Comprehensive Exploratory Data Analysis for Disaster Relief Dataset
Professional EDA with visualizations and insights
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Styling
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

class DisasterDataEDA:
    """Professional EDA class for disaster relief data analysis"""
    
    def __init__(self, data_path):
        """Initialize with dataset path"""
        self.data_path = data_path
        self.df = None
        self.insights = {}
        
    def load_data(self):
        """Load and perform initial inspection"""
        print("="*80)
        print("📊 DISASTER RELIEF DATA ANALYSIS - PHASE 1")
        print("="*80)
        print()
        
        self.df = pd.read_csv(self.data_path)
        
        print(f"✅ Dataset loaded successfully!")
        print(f"📏 Shape: {self.df.shape[0]} records × {self.df.shape[1]} columns")
        print(f"💾 Memory: {self.df.memory_usage(deep=True).sum() / 1024:.2f} KB")
        print()
        
        return self.df
    
    def data_quality_check(self):
        """Comprehensive data quality assessment"""
        print("\n" + "="*80)
        print("🔍 DATA QUALITY ASSESSMENT")
        print("="*80)
        
        # Missing values
        missing = self.df.isnull().sum()
        print(f"\n✅ Missing Values: {missing.sum()} (Perfect!)" if missing.sum() == 0 else f"\n⚠️ Missing Values: {missing.sum()}")
        
        # Duplicates
        duplicates = self.df.duplicated().sum()
        print(f"✅ Duplicate Records: {duplicates} (Clean!)" if duplicates == 0 else f"⚠️ Duplicate Records: {duplicates}")
        
        # Data types
        print(f"\n📋 Data Types:")
        print(self.df.dtypes)
        
        # Unique values
        print(f"\n📊 Unique Values per Column:")
        for col in self.df.columns:
            print(f"   - {col}: {self.df[col].nunique()} unique values")
        
        return {
            'missing': missing.sum(),
            'duplicates': duplicates,
            'dtypes': self.df.dtypes.to_dict()
        }
    
    def categorical_analysis(self):
        """Analyze categorical variables"""
        print("\n" + "="*80)
        print("📊 CATEGORICAL VARIABLES ANALYSIS")
        print("="*80)
        
        categorical_cols = ['location', 'need_type', 'available_resources']
        
        for col in categorical_cols:
            print(f"\n🔹 {col.upper().replace('_', ' ')}:")
            print("-" * 60)
            value_counts = self.df[col].value_counts()
            value_pct = self.df[col].value_counts(normalize=True) * 100
            
            result_df = pd.DataFrame({
                'Count': value_counts,
                'Percentage': value_pct.round(2)
            })
            print(result_df)
            
            self.insights[f'{col}_distribution'] = result_df.to_dict()
    
    def numerical_analysis(self):
        """Analyze numerical variables"""
        print("\n" + "="*80)
        print("📊 NUMERICAL VARIABLES ANALYSIS")
        print("="*80)
        
        numerical_cols = ['urgency_level', 'resource_capacity', 'sentiment_score']
        
        for col in numerical_cols:
            print(f"\n🔹 {col.upper().replace('_', ' ')}:")
            print("-" * 60)
            
            stats = self.df[col].describe()
            print(stats)
            
            print(f"\n   Range: [{self.df[col].min()}, {self.df[col].max()}]")
            print(f"   Median: {self.df[col].median()}")
            print(f"   Mode: {self.df[col].mode().values[0]}")
            print(f"   Skewness: {self.df[col].skew():.3f}")
            print(f"   Kurtosis: {self.df[col].kurtosis():.3f}")
            
            self.insights[f'{col}_stats'] = stats.to_dict()
    
    def temporal_analysis(self):
        """Analyze timestamp patterns"""
        print("\n" + "="*80)
        print("⏰ TEMPORAL ANALYSIS")
        print("="*80)
        
        # Convert timestamp to datetime
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        self.df['date'] = self.df['timestamp'].dt.date
        self.df['hour'] = self.df['timestamp'].dt.hour
        self.df['day_of_week'] = self.df['timestamp'].dt.day_name()
        self.df['month'] = self.df['timestamp'].dt.month_name()
        
        print(f"\n📅 Date Range: {self.df['timestamp'].min()} to {self.df['timestamp'].max()}")
        print(f"📆 Total Days: {(self.df['timestamp'].max() - self.df['timestamp'].min()).days} days")
        
        print(f"\n📊 Requests by Month:")
        month_counts = self.df['month'].value_counts()
        print(month_counts)
        
        print(f"\n📊 Requests by Day of Week:")
        dow_counts = self.df['day_of_week'].value_counts()
        print(dow_counts)
        
        print(f"\n📊 Peak Hours:")
        hour_counts = self.df['hour'].value_counts().head(5)
        print(hour_counts)
    
    def correlation_analysis(self):
        """Analyze correlations between numerical features"""
        print("\n" + "="*80)
        print("🔗 CORRELATION ANALYSIS")
        print("="*80)
        
        numerical_cols = ['urgency_level', 'resource_capacity', 'sentiment_score']
        correlation_matrix = self.df[numerical_cols].corr()
        
        print("\n📊 Correlation Matrix:")
        print(correlation_matrix.round(3))
        
        return correlation_matrix
    
    def create_visualizations(self, output_dir='../results/visualizations'):
        """Create comprehensive visualizations"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*80)
        print("📊 CREATING VISUALIZATIONS")
        print("="*80)
        
        # 1. Need Type Distribution
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Need Type
        need_counts = self.df['need_type'].value_counts()
        axes[0, 0].bar(need_counts.index, need_counts.values, color='steelblue', edgecolor='black')
        axes[0, 0].set_title('Distribution of Need Types', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Need Type')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # Location Distribution
        location_counts = self.df['location'].value_counts()
        axes[0, 1].barh(location_counts.index, location_counts.values, color='coral', edgecolor='black')
        axes[0, 1].set_title('Requests by Location', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Count')
        axes[0, 1].set_ylabel('Location')
        axes[0, 1].grid(axis='x', alpha=0.3)
        
        # Urgency Level Distribution
        urgency_counts = self.df['urgency_level'].value_counts().sort_index()
        colors = ['green', 'yellowgreen', 'gold', 'orange', 'red']
        axes[1, 0].bar(urgency_counts.index, urgency_counts.values, color=colors, edgecolor='black')
        axes[1, 0].set_title('Urgency Level Distribution', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Urgency Level (1=Low, 5=Critical)')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_xticks([1, 2, 3, 4, 5])
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Sentiment Score Distribution
        axes[1, 1].hist(self.df['sentiment_score'], bins=30, color='purple', alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(self.df['sentiment_score'].mean(), color='red', linestyle='--', label=f'Mean: {self.df["sentiment_score"].mean():.3f}')
        axes[1, 1].axvline(0, color='black', linestyle='-', alpha=0.5, label='Neutral')
        axes[1, 1].set_title('Sentiment Score Distribution', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Sentiment Score')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/1_basic_distributions.png', dpi=300, bbox_inches='tight')
        print(f"   ✅ Saved: 1_basic_distributions.png")
        plt.close()
        
        # 2. Urgency vs Sentiment Heatmap
        fig, ax = plt.subplots(figsize=(10, 6))
        urgency_sentiment = self.df.groupby('urgency_level')['sentiment_score'].apply(list)
        
        # Create bins for sentiment
        sentiment_bins = pd.cut(self.df['sentiment_score'], bins=[-1, -0.5, 0, 0.5, 1], 
                                labels=['Very Negative', 'Negative', 'Positive', 'Very Positive'])
        
        heatmap_data = pd.crosstab(self.df['urgency_level'], sentiment_bins)
        sns.heatmap(heatmap_data, annot=True, fmt='d', cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Count'})
        ax.set_title('Urgency Level vs Sentiment Analysis', fontsize=14, fontweight='bold')
        ax.set_xlabel('Sentiment Category')
        ax.set_ylabel('Urgency Level')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/2_urgency_sentiment_heatmap.png', dpi=300, bbox_inches='tight')
        print(f"   ✅ Saved: 2_urgency_sentiment_heatmap.png")
        plt.close()
        
        # 3. Resource Capacity Analysis
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Capacity by Resource Type
        capacity_by_resource = self.df.groupby('available_resources')['resource_capacity'].mean().sort_values()
        axes[0].barh(capacity_by_resource.index, capacity_by_resource.values, color='teal', edgecolor='black')
        axes[0].set_title('Average Resource Capacity by Type', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Average Capacity')
        axes[0].set_ylabel('Resource Type')
        axes[0].grid(axis='x', alpha=0.3)
        
        # Capacity Distribution
        axes[1].boxplot([self.df[self.df['available_resources'] == res]['resource_capacity'].values 
                         for res in self.df['available_resources'].unique()],
                       labels=self.df['available_resources'].unique(),
                       patch_artist=True)
        axes[1].set_title('Resource Capacity Distribution by Type', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Resource Type')
        axes[1].set_ylabel('Capacity')
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/3_resource_capacity_analysis.png', dpi=300, bbox_inches='tight')
        print(f"   ✅ Saved: 3_resource_capacity_analysis.png")
        plt.close()
        
        # 4. Correlation Heatmap
        numerical_cols = ['urgency_level', 'resource_capacity', 'sentiment_score']
        correlation_matrix = self.df[numerical_cols].corr()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(correlation_matrix, annot=True, fmt='.3f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1, ax=ax,
                   cbar_kws={'label': 'Correlation Coefficient'})
        ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/4_correlation_matrix.png', dpi=300, bbox_inches='tight')
        print(f"   ✅ Saved: 4_correlation_matrix.png")
        plt.close()
        
        # 5. Need vs Available Resource Match Analysis
        fig, ax = plt.subplots(figsize=(10, 8))
        match_matrix = pd.crosstab(self.df['need_type'], self.df['available_resources'])
        sns.heatmap(match_matrix, annot=True, fmt='d', cmap='Blues', ax=ax, 
                   cbar_kws={'label': 'Count'}, linewidths=0.5)
        ax.set_title('Need Type vs Available Resource Match Matrix', fontsize=14, fontweight='bold')
        ax.set_xlabel('Available Resources')
        ax.set_ylabel('Need Type')
        
        # Highlight diagonal (perfect matches)
        for i in range(min(match_matrix.shape)):
            ax.add_patch(plt.Rectangle((i, i), 1, 1, fill=False, edgecolor='red', lw=3))
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/5_need_resource_match_matrix.png', dpi=300, bbox_inches='tight')
        print(f"   ✅ Saved: 5_need_resource_match_matrix.png")
        plt.close()
        
        # 6. Time Series Analysis
        if 'timestamp' in self.df.columns:
            daily_requests = self.df.groupby(self.df['timestamp'].dt.date).size()
            
            fig, ax = plt.subplots(figsize=(15, 6))
            ax.plot(daily_requests.index, daily_requests.values, marker='o', linewidth=2, markersize=4, color='steelblue')
            ax.fill_between(daily_requests.index, daily_requests.values, alpha=0.3, color='steelblue')
            ax.set_title('Disaster Relief Requests Over Time', fontsize=14, fontweight='bold')
            ax.set_xlabel('Date')
            ax.set_ylabel('Number of Requests')
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/6_time_series_requests.png', dpi=300, bbox_inches='tight')
            print(f"   ✅ Saved: 6_time_series_requests.png")
            plt.close()
        
        print("\n✅ All visualizations created successfully!")
    
    def generate_insights_report(self):
        """Generate key insights summary"""
        print("\n" + "="*80)
        print("💡 KEY INSIGHTS & FINDINGS")
        print("="*80)
        
        insights = []
        
        # 1. Most requested need type
        top_need = self.df['need_type'].value_counts().index[0]
        top_need_count = self.df['need_type'].value_counts().values[0]
        insights.append(f"📌 Most requested need type: {top_need.upper()} ({top_need_count} requests)")
        
        # 2. Location with most requests
        top_location = self.df['location'].value_counts().index[0]
        top_location_count = self.df['location'].value_counts().values[0]
        insights.append(f"📍 Location with most requests: {top_location} ({top_location_count} requests)")
        
        # 3. Urgency analysis
        avg_urgency = self.df['urgency_level'].mean()
        critical_requests = len(self.df[self.df['urgency_level'] >= 4])
        insights.append(f"⚠️ Average urgency level: {avg_urgency:.2f}/5.0")
        insights.append(f"🚨 Critical requests (urgency ≥4): {critical_requests} ({critical_requests/len(self.df)*100:.1f}%)")
        
        # 4. Sentiment analysis
        avg_sentiment = self.df['sentiment_score'].mean()
        negative_sentiment = len(self.df[self.df['sentiment_score'] < 0])
        insights.append(f"😔 Average sentiment: {avg_sentiment:.3f} ({'Negative' if avg_sentiment < 0 else 'Positive'})")
        insights.append(f"❗ Requests with negative sentiment: {negative_sentiment} ({negative_sentiment/len(self.df)*100:.1f}%)")
        
        # 5. Resource matching
        perfect_matches = len(self.df[self.df['need_type'] == self.df['available_resources']])
        insights.append(f"✅ Perfect need-resource matches: {perfect_matches} ({perfect_matches/len(self.df)*100:.1f}%)")
        
        # 6. Capacity analysis
        avg_capacity = self.df['resource_capacity'].mean()
        insights.append(f"📦 Average resource capacity: {avg_capacity:.0f} units")
        
        # Print all insights
        for i, insight in enumerate(insights, 1):
            print(f"\n{i}. {insight}")
        
        return insights
    
    def run_complete_analysis(self):
        """Execute full EDA pipeline"""
        # Load data
        self.load_data()
        
        # Quality check
        self.data_quality_check()
        
        # Categorical analysis
        self.categorical_analysis()
        
        # Numerical analysis
        self.numerical_analysis()
        
        # Temporal analysis
        self.temporal_analysis()
        
        # Correlation analysis
        self.correlation_analysis()
        
        # Generate visualizations
        self.create_visualizations()
        
        # Generate insights
        self.generate_insights_report()
        
        print("\n" + "="*80)
        print("✅ PHASE 1 COMPLETE - EDA FINISHED!")
        print("="*80)
        print("\n📂 Check results/visualizations/ for all charts")
        print("🎯 Ready to proceed to Phase 2: Feature Engineering\n")
        
        return self.df


# Main execution
if __name__ == "__main__":
    # Initialize EDA
    eda = DisasterDataEDA(data_path='../data/raw/disaster_data.csv')
    
    # Run complete analysis
    df_analyzed = eda.run_complete_analysis()
    
    # Save processed data
    df_analyzed.to_csv('../data/processed/disaster_data_analyzed.csv', index=False)
    print("💾 Analyzed data saved to: data/processed/disaster_data_analyzed.csv")
