"""
Evaluation Metrics for Recommendation System
Professional evaluation framework
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Set
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class RecommendationEvaluator:
    """
    Comprehensive evaluation of recommendation systems
    Implements multiple metrics and comparison tools
    """
    
    def __init__(self):
        self.results = {}
        self.comparison_data = []
    
    @staticmethod
    def precision_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
        """
        Calculate Precision@K
        
        Precision@K = (# of recommended items @K that are relevant) / K
        """
        if k == 0:
            return 0.0
        
        recommended_k = set(recommended[:k])
        relevant_recommended = recommended_k.intersection(relevant)
        
        return len(relevant_recommended) / k
    
    @staticmethod
    def recall_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
        """
        Calculate Recall@K
        
        Recall@K = (# of recommended items @K that are relevant) / (total # of relevant items)
        """
        if len(relevant) == 0:
            return 0.0
        
        recommended_k = set(recommended[:k])
        relevant_recommended = recommended_k.intersection(relevant)
        
        return len(relevant_recommended) / len(relevant)
    
    @staticmethod
    def f1_score_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
        """
        Calculate F1 Score@K
        
        F1 = 2 * (Precision * Recall) / (Precision + Recall)
        """
        precision = RecommendationEvaluator.precision_at_k(recommended, relevant, k)
        recall = RecommendationEvaluator.recall_at_k(recommended, relevant, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    @staticmethod
    def mean_reciprocal_rank(recommended: List[str], relevant: Set[str]) -> float:
        """
        Calculate Mean Reciprocal Rank (MRR)
        
        MRR = 1 / rank of first relevant item
        """
        for i, item in enumerate(recommended, 1):
            if item in relevant:
                return 1.0 / i
        
        return 0.0
    
    @staticmethod
    def ndcg_at_k(recommended: List[str], relevant_scores: Dict[str, float], k: int) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain @K
        
        DCG = Σ (rel_i / log2(i + 1)) for i in [1, k]
        NDCG = DCG / IDCG (Ideal DCG)
        """
        if k == 0:
            return 0.0
        
        # Calculate DCG
        dcg = 0.0
        for i, item in enumerate(recommended[:k], 1):
            relevance = relevant_scores.get(item, 0.0)
            dcg += relevance / np.log2(i + 1)
        
        # Calculate Ideal DCG
        ideal_scores = sorted(relevant_scores.values(), reverse=True)[:k]
        idcg = sum(score / np.log2(i + 1) for i, score in enumerate(ideal_scores, 1))
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    @staticmethod
    def coverage(all_recommendations: List[List[str]], total_items: int) -> float:
        """
        Calculate Coverage
        
        Coverage = (# of unique items recommended) / (total # of items)
        """
        unique_recommended = set()
        for recs in all_recommendations:
            unique_recommended.update(recs)
        
        return len(unique_recommended) / total_items if total_items > 0 else 0.0
    
    @staticmethod
    def diversity(recommendations: List[str], item_features: Dict[str, Set]) -> float:
        """
        Calculate Diversity
        
        Measures how different the recommended items are from each other
        """
        if len(recommendations) <= 1:
            return 0.0
        
        total_distance = 0.0
        count = 0
        
        for i in range(len(recommendations)):
            for j in range(i + 1, len(recommendations)):
                item1 = recommendations[i]
                item2 = recommendations[j]
                
                # Calculate Jaccard distance
                features1 = item_features.get(item1, set())
                features2 = item_features.get(item2, set())
                
                intersection = len(features1.intersection(features2))
                union = len(features1.union(features2))
                
                if union > 0:
                    similarity = intersection / union
                    distance = 1 - similarity
                    total_distance += distance
                    count += 1
        
        return total_distance / count if count > 0 else 0.0
    
    @staticmethod
    def hit_rate_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
        """
        Calculate Hit Rate@K (binary: did we recommend any relevant item?)
        """
        recommended_k = set(recommended[:k])
        return 1.0 if len(recommended_k.intersection(relevant)) > 0 else 0.0
    
    def evaluate_single_recommendation(self, recommended: List[Dict], 
                                      relevant_items: Set[str],
                                      k_values: List[int] = None) -> Dict[str, float]:
        """
        Evaluate a single recommendation
        """
        if k_values is None:
            k_values = [1, 3, 5, 10]
        
        # Extract resource IDs
        recommended_ids = [rec['resource_id'] for rec in recommended]
        
        results = {}
        
        for k in k_values:
            results[f'Precision@{k}'] = self.precision_at_k(recommended_ids, relevant_items, k)
            results[f'Recall@{k}'] = self.recall_at_k(recommended_ids, relevant_items, k)
            results[f'F1@{k}'] = self.f1_score_at_k(recommended_ids, relevant_items, k)
            results[f'HitRate@{k}'] = self.hit_rate_at_k(recommended_ids, relevant_items, k)
        
        results['MRR'] = self.mean_reciprocal_rank(recommended_ids, relevant_items)
        
        return results
    
    def create_relevant_set(self, request: Dict, all_resources: pd.DataFrame) -> Set[str]:
        """
        Create ground truth relevant set based on request
        
        Relevance criteria:
        - Same need type as available resource (perfect match)
        - High capacity
        - Close location
        """
        relevant = set()
        
        request_location = request['location']
        request_need = request['need_type']
        
        for idx, resource in all_resources.iterrows():
            # Perfect type match
            if resource['available_resources'] == request_need:
                relevant.add(resource['request_id'])
            # High capacity partial match
            elif resource['resource_capacity'] >= 300:
                relevant.add(resource['request_id'])
            # Same location
            elif resource['location'] == request_location:
                relevant.add(resource['request_id'])
        
        return relevant
    
    def evaluate_recommender_system(self, recommender, data: pd.DataFrame, 
                                   sample_size: int = 20, k_values: List[int] = None) -> pd.DataFrame:
        """
        Evaluate entire recommender system on sample requests
        """
        if k_values is None:
            k_values = [1, 3, 5, 10]
        
        print(f"\n🧪 Evaluating {recommender.name}...")
        print(f"   Sample size: {sample_size} requests")
        
        # Sample requests
        sampled_requests = data.sample(min(sample_size, len(data)), random_state=42)
        
        all_results = []
        
        for idx, request in sampled_requests.iterrows():
            request_dict = request.to_dict()
            request_id = request['request_id']
            
            # Get resources (excluding the request itself)
            resources = data[data['request_id'] != request_id]
            
            # Get recommendations
            try:
                recommendations = recommender.recommend(request_dict, resources, top_k=max(k_values))
                
                # Create relevant set
                relevant_set = self.create_relevant_set(request_dict, resources)
                
                # Evaluate
                metrics = self.evaluate_single_recommendation(recommendations, relevant_set, k_values)
                metrics['request_id'] = request_id
                
                all_results.append(metrics)
            except Exception as e:
                print(f"   ⚠️ Error evaluating {request_id}: {e}")
                continue
        
        # Convert to DataFrame
        results_df = pd.DataFrame(all_results)
        
        # Calculate averages
        avg_results = results_df.drop('request_id', axis=1).mean()
        
        print(f"\n📊 Average Metrics for {recommender.name}:")
        print("-" * 60)
        for metric, value in avg_results.items():
            print(f"   {metric:20s}: {value:.4f}")
        
        return results_df
    
    def compare_recommenders(self, recommenders: Dict, data: pd.DataFrame, 
                            sample_size: int = 20) -> pd.DataFrame:
        """
        Compare multiple recommender systems
        """
        print("\n" + "="*80)
        print("📊 RECOMMENDER SYSTEM COMPARISON")
        print("="*80)
        
        comparison_results = {}
        
        for name, recommender in recommenders.items():
            results = self.evaluate_recommender_system(recommender, data, sample_size)
            avg_results = results.drop('request_id', axis=1).mean()
            comparison_results[name] = avg_results
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(comparison_results).T
        
        print("\n" + "="*80)
        print("📈 COMPARISON SUMMARY")
        print("="*80)
        print(comparison_df.round(4))
        
        return comparison_df
    
    def visualize_comparison(self, comparison_df: pd.DataFrame, output_path: str = None):
        """
        Create visualization of recommender comparison
        """
        # Select key metrics for visualization
        key_metrics = ['Precision@5', 'Recall@5', 'F1@5', 'MRR']
        
        # Filter available metrics
        available_metrics = [m for m in key_metrics if m in comparison_df.columns]
        
        if not available_metrics:
            print("⚠️ No metrics available for visualization")
            return
        
        # Create subplots
        fig, axes = plt.subplots(1, len(available_metrics), figsize=(16, 5))
        
        if len(available_metrics) == 1:
            axes = [axes]
        
        for ax, metric in zip(axes, available_metrics):
            values = comparison_df[metric]
            colors = ['steelblue', 'coral', 'green'][:len(values)]
            
            ax.bar(values.index, values.values, color=colors, edgecolor='black', alpha=0.8)
            ax.set_title(metric, fontsize=14, fontweight='bold')
            ax.set_ylabel('Score')
            ax.set_ylim(0, min(1.0, values.max() * 1.2))
            ax.grid(axis='y', alpha=0.3)
            ax.tick_params(axis='x', rotation=15)
            
            # Add value labels
            for i, v in enumerate(values.values):
                ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"\n✅ Comparison visualization saved to: {output_path}")
        
        plt.close()
    
    def generate_evaluation_report(self, comparison_df: pd.DataFrame, 
                                  output_path: str = 'results/metrics/evaluation_report.txt'):
        """
        Generate detailed evaluation report
        """
        with open(output_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("DISASTER RELIEF RECOMMENDATION SYSTEM - EVALUATION REPORT\n")
            f.write("="*80 + "\n\n")
            
            f.write("METRIC DEFINITIONS:\n")
            f.write("-" * 80 + "\n")
            f.write("• Precision@K: % of recommended items (top K) that are relevant\n")
            f.write("• Recall@K: % of relevant items that appear in top K recommendations\n")
            f.write("• F1@K: Harmonic mean of Precision and Recall\n")
            f.write("• MRR (Mean Reciprocal Rank): 1 / rank of first relevant item\n")
            f.write("• Hit Rate@K: % of requests with at least one relevant item in top K\n\n")
            
            f.write("COMPARISON RESULTS:\n")
            f.write("-" * 80 + "\n")
            f.write(comparison_df.to_string())
            f.write("\n\n")
            
            f.write("BEST PERFORMING MODELS:\n")
            f.write("-" * 80 + "\n")
            for col in comparison_df.columns:
                best_model = comparison_df[col].idxmax()
                best_score = comparison_df[col].max()
                f.write(f"• {col:20s}: {best_model:15s} ({best_score:.4f})\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("Report generated successfully!\n")
            f.write("="*80 + "\n")
        
        print(f"✅ Evaluation report saved to: {output_path}")


# Main execution
if __name__ == "__main__":
    from recommender import RuleBasedRecommender, MLBasedRecommender, HybridRecommender
    
    print("="*80)
    print("📊 EVALUATION MODULE - TESTING")
    print("="*80)
    
    # Load data
    print("\n📥 Loading data...")
    data = pd.read_csv('data/processed/disaster_data_engineered.csv')
    print(f"✅ Loaded {len(data)} records")
    
    # Initialize recommenders
    recommenders = {
        'Rule-Based': RuleBasedRecommender(),
        'ML-Based': MLBasedRecommender(),
        'Hybrid': HybridRecommender()
    }
    
    # Initialize evaluator
    evaluator = RecommendationEvaluator()
    
    # Compare recommenders
    comparison_results = evaluator.compare_recommenders(recommenders, data, sample_size=30)
    
    # Visualize
    evaluator.visualize_comparison(
        comparison_results, 
        output_path='results/visualizations/5_recommender_comparison.png'
    )
    
    # Generate report
    evaluator.generate_evaluation_report(
        comparison_results,
        output_path='results/metrics/evaluation_report.txt'
    )
    
    print("\n" + "="*80)
    print("✅ Phase 2 - Part 3 Complete: Evaluation Module Ready!")
    print("="*80)
