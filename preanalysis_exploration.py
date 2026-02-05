"""
Step 2: Pre-analysis Exploration for Nyamagabe Irish Potato Farming Analysis
Analyzing feature relationships and statistical evidence for emissions and yield influences
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_dataset():
    """
    Load the preprocessed dataset
    """
    df = pd.read_csv('nyamagabe_potato_dataset_raw.csv')
    print(f"Dataset loaded: {df.shape}")
    return df

def analyze_feature_importance(df, target_columns):
    """
    Analyze feature importance using multiple methods
    """
    # Separate features and targets
    feature_columns = [col for col in df.columns if col not in target_columns]
    X = df[feature_columns]
    
    results = {}
    
    for target in target_columns:
        y = df[target]
        
        # Method 1: Pearson correlation
        correlations = X.corrwith(y).abs().sort_values(ascending=False)
        
        # Method 2: Mutual information
        mi_scores = mutual_info_regression(X, y, random_state=42)
        mi_series = pd.Series(mi_scores, index=feature_columns).sort_values(ascending=False)
        
        # Method 3: Random Forest importance
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X, y)
        rf_importance = pd.Series(rf.feature_importances_, index=feature_columns).sort_values(ascending=False)
        
        results[target] = {
            'correlation': correlations,
            'mutual_info': mi_series,
            'random_forest': rf_importance
        }
    
    return results

def statistical_significance_tests(df, target_columns):
    """
    Perform statistical significance tests
    """
    feature_columns = [col for col in df.columns if col not in target_columns]
    X = df[feature_columns]
    
    significance_results = {}
    
    for target in target_columns:
        y = df[target]
        target_results = {}
        
        for feature in feature_columns:
            # Pearson correlation with p-value
            corr_coef, p_value = stats.pearsonr(X[feature], y)
            
            # Store results
            target_results[feature] = {
                'correlation': corr_coef,
                'p_value': p_value,
                'is_significant': p_value < 0.05,
                'effect_size': abs(corr_coef)
            }
        
        # Convert to DataFrame and sort by effect size
        significance_results[target] = pd.DataFrame(target_results).T
        significance_results[target] = significance_results[target].sort_values('effect_size', ascending=False)
    
    return significance_results

def identify_key_influencers(results, significance_results, top_n=10):
    """
    Identify key influencers for each target variable
    """
    key_influencers = {}
    
    for target in results.keys():
        # Get top features from each method
        top_corr = results[target]['correlation'].head(top_n).index.tolist()
        top_mi = results[target]['mutual_info'].head(top_n).index.tolist()
        top_rf = results[target]['random_forest'].head(top_n).index.tolist()
        
        # Get significant features
        significant_features = significance_results[target][
            significance_results[target]['is_significant']
        ].index.tolist()
        
        # Find common features across methods
        all_features = list(set(top_corr + top_mi + top_rf))
        feature_scores = {}
        
        for feature in all_features:
            score = 0
            if feature in top_corr:
                score += (top_n - top_corr.index(feature)) + 1
            if feature in top_mi:
                score += (top_n - top_mi.index(feature)) + 1
            if feature in top_rf:
                score += (top_n - top_rf.index(feature)) + 1
            if feature in significant_features:
                score += 5  # Bonus for statistical significance
            
            feature_scores[feature] = score
        
        # Sort by combined score
        sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
        key_influencers[target] = [feature for feature, score in sorted_features[:top_n]]
    
    return key_influencers

def analyze_yield_vs_emissions_relationships(df):
    """
    Analyze relationships between yield and emissions
    """
    target_columns = ['yield_kg_ha', 'co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']
    
    relationships = {}
    
    # Correlations between yield and emissions
    yield_emissions_corr = df[target_columns].corr()['yield_kg_ha'].drop('yield_kg_ha')
    relationships['yield_emissions_correlations'] = yield_emissions_corr
    
    # Features that influence both yield and emissions
    feature_columns = [col for col in df.columns if col not in target_columns]
    
    # Find features with significant correlation to both yield and at least one emission
    dual_influence_features = {}
    
    for feature in feature_columns:
        yield_corr, yield_p = stats.pearsonr(df[feature], df['yield_kg_ha'])
        
        for emission in ['co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']:
            emission_corr, emission_p = stats.pearsonr(df[feature], df[emission])
            
            if yield_p < 0.05 and emission_p < 0.05:
                if feature not in dual_influence_features:
                    dual_influence_features[feature] = {}
                dual_influence_features[feature][emission] = {
                    'yield_correlation': yield_corr,
                    'emission_correlation': emission_corr,
                    'yield_p_value': yield_p,
                    'emission_p_value': emission_p
                }
    
    relationships['dual_influence_features'] = dual_influence_features
    
    return relationships

def create_feature_importance_visualizations(results, significance_results):
    """
    Create comprehensive visualizations of feature importance
    """
    fig, axes = plt.subplots(3, 2, figsize=(20, 25))
    fig.suptitle('Feature Importance Analysis for Agricultural Targets', fontsize=16, fontweight='bold')
    
    targets = ['yield_kg_ha', 'co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']
    
    # Plot 1: Top features for yield
    ax = axes[0, 0]
    top_yield_features = results['yield_kg_ha']['correlation'].head(10)
    bars = ax.barh(range(len(top_yield_features)), top_yield_features.values)
    ax.set_yticks(range(len(top_yield_features)))
    ax.set_yticklabels(top_yield_features.index)
    ax.set_xlabel('Pearson Correlation Coefficient')
    ax.set_title('Top 10 Features Influencing Potato Yield')
    ax.grid(axis='x', alpha=0.3)
    
    # Color bars by correlation direction
    for i, bar in enumerate(bars):
        if top_yield_features.iloc[i] > 0:
            bar.set_color('green')
        else:
            bar.set_color('red')
    
    # Plot 2: Top features for CO2 emissions
    ax = axes[0, 1]
    top_co2_features = results['co2_emissions']['correlation'].head(10)
    bars = ax.barh(range(len(top_co2_features)), top_co2_features.values)
    ax.set_yticks(range(len(top_co2_features)))
    ax.set_yticklabels(top_co2_features.index)
    ax.set_xlabel('Pearson Correlation Coefficient')
    ax.set_title('Top 10 Features Influencing CO₂ Emissions')
    ax.grid(axis='x', alpha=0.3)
    
    for i, bar in enumerate(bars):
        if top_co2_features.iloc[i] > 0:
            bar.set_color('orange')
        else:
            bar.set_color('blue')
    
    # Plot 3: Random Forest importance comparison
    ax = axes[1, 0]
    rf_comparison = pd.DataFrame({
        'Yield': results['yield_kg_ha']['random_forest'].head(10),
        'CO₂': results['co2_emissions']['random_forest'].head(10),
        'N₂O': results['n2o_emissions']['random_forest'].head(10)
    })
    rf_comparison.plot(kind='bar', ax=ax)
    ax.set_title('Random Forest Feature Importance Comparison')
    ax.set_ylabel('Importance Score')
    ax.legend(title='Target Variable')
    ax.tick_params(axis='x', rotation=45)
    
    # Plot 4: Mutual information scores
    ax = axes[1, 1]
    mi_comparison = pd.DataFrame({
        'Yield': results['yield_kg_ha']['mutual_info'].head(10),
        'GHG Equivalent': results['ghg_equivalent']['mutual_info'].head(10)
    })
    mi_comparison.plot(kind='bar', ax=ax)
    ax.set_title('Mutual Information Scores Comparison')
    ax.set_ylabel('MI Score')
    ax.legend(title='Target Variable')
    ax.tick_params(axis='x', rotation=45)
    
    # Plot 5: Statistical significance heatmap
    ax = axes[2, 0]
    # Select top features for readability
    top_features_for_heatmap = feature_columns[:12]  # Reduced for better visualization
    significance_matrix = pd.DataFrame(index=top_features_for_heatmap)
    
    for target in ['yield_kg_ha', 'co2_emissions', 'n2o_emissions', 'ghg_equivalent']:
        sig_data = significance_results[target]['is_significant'].loc[top_features_for_heatmap]
        significance_matrix[target.replace('_kg_ha', '').replace('_emissions', '')] = sig_data.astype(int)
    
    sns.heatmap(significance_matrix.T, annot=True, cmap='RdYlGn', ax=ax, cbar_kws={'label': 'Significant (p<0.05)'})
    ax.set_title('Statistical Significance of Feature-Target Relationships')
    ax.set_xlabel('Features')
    ax.set_ylabel('Target Variables')
    
    # Plot 6: Effect size visualization
    ax = axes[2, 1]
    effect_sizes = pd.DataFrame()
    for target in ['yield_kg_ha', 'co2_emissions', 'n2o_emissions']:
        top_features = significance_results[target].head(10)
        effect_sizes[target.replace('_kg_ha', '').replace('_emissions', '')] = top_features['effect_size']
    
    effect_sizes.plot(kind='bar', ax=ax)
    ax.set_title('Effect Sizes of Top Features')
    ax.set_ylabel('Absolute Correlation Coefficient')
    ax.legend(title='Target Variable')
    ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('feature_importance_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def generate_analytical_report(df, results, significance_results, key_influencers, relationships):
    """
    Generate comprehensive analytical report
    """
    print("=" * 80)
    print("STEP 2: PRE-ANALYSIS EXPLORATION - ANALYTICAL REPORT")
    print("=" * 80)
    
    print("\n1. FEATURES MOST STRONGLY INFLUENCING GREENHOUSE GAS EMISSIONS")
    print("-" * 60)
    
    emissions_targets = ['co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']
    
    for emission in emissions_targets:
        print(f"\n{emission.upper().replace('_', ' ')}:")
        top_features = results[emission]['correlation'].head(5)
        for i, (feature, corr) in enumerate(top_features.items(), 1):
            p_val = significance_results[emission].loc[feature, 'p_value']
            direction = "positive" if corr > 0 else "negative"
            print(f"  {i}. {feature}: {direction} correlation (r={corr:.3f}, p={p_val:.4f})")
    
    print("\n2. FEATURES MOST STRONGLY INFLUENCING YIELD")
    print("-" * 50)
    
    print("\nPotato Yield (kg/ha):")
    top_yield_features = results['yield_kg_ha']['correlation'].head(10)
    for i, (feature, corr) in enumerate(top_yield_features.items(), 1):
        p_val = significance_results['yield_kg_ha'].loc[feature, 'p_value']
        direction = "positive" if corr > 0 else "negative"
        print(f"  {i}. {feature}: {direction} correlation (r={corr:.3f}, p={p_val:.4f})")
    
    print("\n3. FEATURES INFLUENCING BOTH YIELD AND EMISSIONS SIMULTANEOUSLY")
    print("-" * 65)
    
    dual_features = relationships['dual_influence_features']
    if dual_features:
        print(f"\nFound {len(dual_features)} features significantly influencing both yield and emissions:")
        
        for feature, emissions_data in list(dual_features.items())[:10]:  # Top 10
            print(f"\n  {feature}:")
            for emission, data in emissions_data.items():
                yield_dir = "positive" if data['yield_correlation'] > 0 else "negative"
                emission_dir = "positive" if data['emission_correlation'] > 0 else "negative"
                print(f"    - Yield: {yield_dir} (r={data['yield_correlation']:.3f})")
                print(f"    - {emission.replace('_', ' ').title()}: {emission_dir} (r={data['emission_correlation']:.3f})")
    else:
        print("\nNo features found with significant influence on both yield and emissions simultaneously.")
    
    print("\n4. YIELD VS EMISSIONS RELATIONSHIPS")
    print("-" * 40)
    
    yield_emissions_corr = relationships['yield_emissions_correlations']
    print("\nCorrelation between yield and individual emissions:")
    for emission, corr in yield_emissions_corr.items():
        direction = "positive" if corr > 0 else "negative"
        strength = "strong" if abs(corr) > 0.5 else "moderate" if abs(corr) > 0.3 else "weak"
        print(f"  - {emission.replace('_', ' ').title()}: {direction} ({strength}, r={corr:.3f})")
    
    print("\n5. KEY INSIGHTS FOR FARMERS")
    print("-" * 30)
    
    # Identify features that increase yield but decrease emissions (ideal scenario)
    ideal_features = []
    for feature in dual_features:
        yield_corr = dual_features[feature].get('ghg_equivalent', {}).get('yield_correlation', 0)
        emission_corr = dual_features[feature].get('ghg_equivalent', {}).get('emission_correlation', 0)
        if yield_corr > 0 and emission_corr < 0:
            ideal_features.append(feature)
    
    if ideal_features:
        print(f"\nOptimal features that increase yield while reducing GHG emissions:")
        for feature in ideal_features[:5]:
            print(f"  - {feature}")
    
    # Identify features that require trade-offs
    tradeoff_features = []
    for feature in dual_features:
        yield_corr = dual_features[feature].get('ghg_equivalent', {}).get('yield_correlation', 0)
        emission_corr = dual_features[feature].get('ghg_equivalent', {}).get('emission_correlation', 0)
        if yield_corr > 0 and emission_corr > 0:
            tradeoff_features.append((feature, yield_corr, emission_corr))
    
    if tradeoff_features:
        print(f"\nFeatures requiring management trade-offs (increase both yield and emissions):")
        tradeoff_features.sort(key=lambda x: x[1], reverse=True)  # Sort by yield impact
        for feature, yield_corr, emission_corr in tradeoff_features[:5]:
            print(f"  - {feature}: Yield +{yield_corr:.3f}, GHG +{emission_corr:.3f}")
    
    print("\n" + "=" * 80)
    print("PRE-ANALYSIS EXPLORATION COMPLETED")
    print("=" * 80)
    
    return {
        'top_emission_features': {emission: results[emission]['correlation'].head(5).index.tolist() 
                                 for emission in emissions_targets},
        'top_yield_features': results['yield_kg_ha']['correlation'].head(10).index.tolist(),
        'dual_influence_features': list(dual_features.keys()),
        'ideal_features': ideal_features,
        'tradeoff_features': tradeoff_features
    }

def main():
    """
    Main function to execute pre-analysis exploration
    """
    print("Loading dataset...")
    df = load_dataset()
    
    # Define target columns
    target_columns = ['yield_kg_ha', 'co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']
    global feature_columns
    feature_columns = [col for col in df.columns if col not in target_columns]
    
    print("\nAnalyzing feature importance using multiple methods...")
    results = analyze_feature_importance(df, target_columns)
    
    print("\nPerforming statistical significance tests...")
    significance_results = statistical_significance_tests(df, target_columns)
    
    print("\nIdentifying key influencers...")
    key_influencers = identify_key_influencers(results, significance_results)
    
    print("\nAnalyzing yield vs emissions relationships...")
    relationships = analyze_yield_vs_emissions_relationships(df)
    
    print("\nCreating visualizations...")
    create_feature_importance_visualizations(results, significance_results)
    
    print("\nGenerating analytical report...")
    report_summary = generate_analytical_report(df, results, significance_results, key_influencers, relationships)
    
    # Save results
    import pickle
    with open('preanalysis_results.pkl', 'wb') as f:
        pickle.dump({
            'results': results,
            'significance_results': significance_results,
            'key_influencers': key_influencers,
            'relationships': relationships,
            'report_summary': report_summary
        }, f)
    
    print("\nPre-analysis results saved to preanalysis_results.pkl")
    
    return df, results, significance_results, key_influencers, relationships, report_summary

if __name__ == "__main__":
    df, results, significance_results, key_influencers, relationships, report_summary = main()
