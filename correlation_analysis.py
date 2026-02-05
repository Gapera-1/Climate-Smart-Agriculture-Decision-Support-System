"""
Step 3: Correlation Analysis for Nyamagabe Irish Potato Farming Analysis
Creating full correlation matrix with all variables using Pearson correlation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("RdBu_r")

def load_dataset():
    """
    Load the preprocessed dataset
    """
    df = pd.read_csv('nyamagabe_potato_dataset_raw.csv')
    print(f"Dataset loaded: {df.shape}")
    return df

def calculate_full_correlation_matrix(df):
    """
    Calculate Pearson correlation matrix for all variables
    """
    print("Calculating Pearson correlation matrix...")
    
    # Calculate correlation matrix
    correlation_matrix = df.corr(method='pearson')
    
    # Verify diagonal values are 1
    np.fill_diagonal(correlation_matrix.values, 1.0)
    
    # Verify values are between -1 and +1
    assert correlation_matrix.min().min() >= -1.0, "Correlation values must be >= -1"
    assert correlation_matrix.max().max() <= 1.0, "Correlation values must be <= 1"
    
    print(f"Correlation matrix shape: {correlation_matrix.shape}")
    print(f"Value range: [{correlation_matrix.min().min():.3f}, {correlation_matrix.max().max():.3f}]")
    
    return correlation_matrix

def validate_correlation_matrix(correlation_matrix):
    """
    Validate correlation matrix properties
    """
    print("\nValidating correlation matrix...")
    
    # Check diagonal values
    diagonal_values = np.diag(correlation_matrix)
    if not np.allclose(diagonal_values, 1.0):
        print("WARNING: Not all diagonal values are exactly 1.0")
        print(f"Diagonal values range: [{diagonal_values.min():.6f}, {diagonal_values.max():.6f}]")
    else:
        print("✓ All diagonal values are 1.0")
    
    # Check value ranges
    min_val = correlation_matrix.min().min()
    max_val = correlation_matrix.max().max()
    if min_val >= -1.0 and max_val <= 1.0:
        print(f"✓ All values are within valid range: [{min_val:.3f}, {max_val:.3f}]")
    else:
        print(f"WARNING: Values outside valid range: [{min_val:.3f}, {max_val:.3f}]")
    
    # Check symmetry
    if np.allclose(correlation_matrix, correlation_matrix.T):
        print("✓ Matrix is symmetric")
    else:
        print("WARNING: Matrix is not symmetric")
    
    # Count significant correlations
    significant_correlations = 0
    total_pairs = 0
    
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            total_pairs += 1
            corr_val = correlation_matrix.iloc[i, j]
            if abs(corr_val) > 0.3:  # Moderate correlation threshold
                significant_correlations += 1
    
    print(f"✓ Found {significant_correlations} moderate/strong correlations out of {total_pairs} pairs")
    
    return True

def create_correlation_heatmap(correlation_matrix, figsize=(20, 16)):
    """
    Create publication-quality correlation heatmap
    """
    print("Creating correlation heatmap...")
    
    # Create figure with proper size for publication
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create custom colormap
    cmap = sns.diverging_palette(240, 10, as_cmap=True)
    
    # Generate heatmap with annotations
    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt='.2f',
        cmap=cmap,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={
            'shrink': 0.8,
            'label': 'Pearson Correlation Coefficient',
            'orientation': 'vertical'
        },
        ax=ax,
        annot_kws={'size': 8}  # Smaller font for better readability
    )
    
    # Customize the plot
    ax.set_title(
        'Full Correlation Matrix: Soil Parameters, Weather Parameters, and Agricultural Outcomes\n' +
        'Nyamagabe Irish Potato Farming Dataset',
        fontsize=16,
        fontweight='bold',
        pad=20
    )
    
    # Rotate labels for better readability
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    plt.setp(ax.get_yticklabels(), rotation=0)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save high-resolution version
    plt.savefig('correlation_matrix_heatmap.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('correlation_matrix_heatmap.pdf', bbox_inches='tight', facecolor='white')
    
    print("✓ Correlation heatmap saved as PNG and PDF")
    plt.show()
    
    return fig, ax

def analyze_key_correlations(correlation_matrix):
    """
    Analyze and report key correlations
    """
    print("\n" + "="*80)
    print("KEY CORRELATION ANALYSIS")
    print("="*80)
    
    # Define variable groups
    soil_params = ['nitrogen', 'phosphorus', 'potassium', 'calcium', 'magnesium', 
                   'ph', 'organic_carbon', 'organic_matter', 'cec', 'electrical_conductivity',
                   'sand_percentage', 'silt_percentage', 'clay_percentage', 'bulk_density',
                   'soil_moisture', 'water_holding_capacity']
    
    weather_params = ['rainfall', 'temperature_avg', 'temperature_max', 'temperature_min',
                     'humidity', 'solar_radiation', 'wind_speed', 'evapotranspiration']
    
    target_vars = ['yield_kg_ha', 'co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']
    
    # Function to get top correlations
    def get_top_correlations(target, n=5):
        correlations = correlation_matrix[target].drop(target).sort_values(key=abs, ascending=False)
        return correlations.head(n)
    
    print("\n1. TOP CORRELATIONS WITH TARGET VARIABLES")
    print("-" * 50)
    
    for target in target_vars:
        print(f"\n{target.upper().replace('_', ' ')}:")
        top_corr = get_top_correlations(target, 5)
        for i, (feature, corr) in enumerate(top_corr.items(), 1):
            strength = "strong" if abs(corr) > 0.7 else "moderate" if abs(corr) > 0.5 else "weak"
            direction = "positive" if corr > 0 else "negative"
            print(f"  {i}. {feature}: {direction} {strength} (r={corr:.3f})")
    
    print("\n2. SOIL PARAMETER INTERCORRELATIONS")
    print("-" * 40)
    
    # Find strongest soil-soil correlations
    soil_corr_matrix = correlation_matrix.loc[soil_params, soil_params]
    soil_corr_values = []
    
    for i in range(len(soil_params)):
        for j in range(i+1, len(soil_params)):
            param1 = soil_params[i]
            param2 = soil_params[j]
            corr_val = soil_corr_matrix.loc[param1, param2]
            soil_corr_values.append((abs(corr_val), param1, param2, corr_val))
    
    soil_corr_values.sort(reverse=True)
    print("Top 10 soil parameter correlations:")
    for i, (abs_corr, param1, param2, corr) in enumerate(soil_corr_values[:10], 1):
        direction = "positive" if corr > 0 else "negative"
        strength = "strong" if abs_corr > 0.7 else "moderate" if abs_corr > 0.5 else "weak"
        print(f"  {i}. {param1} ↔ {param2}: {direction} {strength} (r={corr:.3f})")
    
    print("\n3. WEATHER PARAMETER INTERCORRELATIONS")
    print("-" * 45)
    
    # Find strongest weather-weather correlations
    weather_corr_matrix = correlation_matrix.loc[weather_params, weather_params]
    weather_corr_values = []
    
    for i in range(len(weather_params)):
        for j in range(i+1, len(weather_params)):
            param1 = weather_params[i]
            param2 = weather_params[j]
            corr_val = weather_corr_matrix.loc[param1, param2]
            weather_corr_values.append((abs(corr_val), param1, param2, corr_val))
    
    weather_corr_values.sort(reverse=True)
    print("Top 10 weather parameter correlations:")
    for i, (abs_corr, param1, param2, corr) in enumerate(weather_corr_values[:10], 1):
        direction = "positive" if corr > 0 else "negative"
        strength = "strong" if abs_corr > 0.7 else "moderate" if abs_corr > 0.5 else "weak"
        print(f"  {i}. {param1} ↔ {param2}: {direction} {strength} (r={corr:.3f})")
    
    print("\n4. YIELD vs EMISSIONS CORRELATIONS")
    print("-" * 40)
    
    for emission in ['co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']:
        corr = correlation_matrix.loc['yield_kg_ha', emission]
        direction = "positive" if corr > 0 else "negative"
        strength = "strong" if abs(corr) > 0.7 else "moderate" if abs(corr) > 0.5 else "weak"
        print(f"  Yield ↔ {emission.replace('_', ' ').title()}: {direction} {strength} (r={corr:.3f})")
    
    print("\n5. SUMMARY STATISTICS")
    print("-" * 20)
    
    # Overall correlation statistics
    all_correlations = []
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            all_correlations.append(abs(correlation_matrix.iloc[i, j]))
    
    all_correlations = np.array(all_correlations)
    
    print(f"Total variable pairs: {len(all_correlations)}")
    print(f"Mean absolute correlation: {all_correlations.mean():.3f}")
    print(f"Median absolute correlation: {np.median(all_correlations):.3f}")
    print(f"Strong correlations (|r| > 0.7): {np.sum(all_correlations > 0.7)}")
    print(f"Moderate correlations (0.5 < |r| ≤ 0.7): {np.sum((all_correlations > 0.5) & (all_correlations <= 0.7))}")
    print(f"Weak correlations (0.3 < |r| ≤ 0.5): {np.sum((all_correlations > 0.3) & (all_correlations <= 0.5))}")
    print(f"Very weak correlations (|r| ≤ 0.3): {np.sum(all_correlations <= 0.3)}")
    
    return {
        'total_pairs': len(all_correlations),
        'mean_abs_corr': all_correlations.mean(),
        'median_abs_corr': np.median(all_correlations),
        'strong_correlations': np.sum(all_correlations > 0.7),
        'moderate_correlations': np.sum((all_correlations > 0.5) & (all_correlations <= 0.7)),
        'weak_correlations': np.sum((all_correlations > 0.3) & (all_correlations <= 0.5)),
        'very_weak_correlations': np.sum(all_correlations <= 0.3)
    }

def create_focused_correlation_plots(correlation_matrix):
    """
    Create focused correlation plots for specific variable groups
    """
    print("\nCreating focused correlation plots...")
    
    # Define variable groups
    soil_params = ['nitrogen', 'phosphorus', 'potassium', 'calcium', 'magnesium', 
                   'ph', 'organic_carbon', 'organic_matter', 'cec', 'electrical_conductivity',
                   'sand_percentage', 'silt_percentage', 'clay_percentage', 'bulk_density',
                   'soil_moisture', 'water_holding_capacity']
    
    weather_params = ['rainfall', 'temperature_avg', 'temperature_max', 'temperature_min',
                     'humidity', 'solar_radiation', 'wind_speed', 'evapotranspiration']
    
    target_vars = ['yield_kg_ha', 'co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    fig.suptitle('Focused Correlation Matrices by Variable Group', fontsize=16, fontweight='bold')
    
    # 1. Soil parameters correlation
    ax1 = axes[0, 0]
    soil_corr = correlation_matrix.loc[soil_params, soil_params]
    sns.heatmap(soil_corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, 
                square=True, ax=ax1, cbar_kws={'shrink': 0.8})
    ax1.set_title('Soil Parameters Correlation Matrix', fontweight='bold')
    plt.setp(ax1.get_xticklabels(), rotation=45, ha='right')
    plt.setp(ax1.get_yticklabels(), rotation=0)
    
    # 2. Weather parameters correlation
    ax2 = axes[0, 1]
    weather_corr = correlation_matrix.loc[weather_params, weather_params]
    sns.heatmap(weather_corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                square=True, ax=ax2, cbar_kws={'shrink': 0.8})
    ax2.set_title('Weather Parameters Correlation Matrix', fontweight='bold')
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
    plt.setp(ax2.get_yticklabels(), rotation=0)
    
    # 3. Target variables correlation
    ax3 = axes[1, 0]
    target_corr = correlation_matrix.loc[target_vars, target_vars]
    sns.heatmap(target_corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                square=True, ax=ax3, cbar_kws={'shrink': 0.8})
    ax3.set_title('Target Variables Correlation Matrix', fontweight='bold')
    plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')
    plt.setp(ax3.get_yticklabels(), rotation=0)
    
    # 4. Features vs Targets correlation
    ax4 = axes[1, 1]
    feature_target_corr = correlation_matrix.loc[soil_params + weather_params, target_vars]
    sns.heatmap(feature_target_corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                square=True, ax=ax4, cbar_kws={'shrink': 0.8})
    ax4.set_title('Features vs Targets Correlation Matrix', fontweight='bold')
    plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')
    plt.setp(ax4.get_yticklabels(), rotation=0)
    
    plt.tight_layout()
    plt.savefig('focused_correlation_matrices.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('focused_correlation_matrices.pdf', bbox_inches='tight', facecolor='white')
    
    print("✓ Focused correlation plots saved as PNG and PDF")
    plt.show()
    
    return fig, axes

def save_correlation_data(correlation_matrix, summary_stats):
    """
    Save correlation matrix and summary statistics
    """
    print("\nSaving correlation data...")
    
    # Save correlation matrix to CSV
    correlation_matrix.to_csv('full_correlation_matrix.csv')
    print("✓ Full correlation matrix saved to CSV")
    
    # Save summary statistics
    with open('correlation_summary.txt', 'w', encoding='utf-8') as f:
        f.write("CORRELATION ANALYSIS SUMMARY\n")
        f.write("="*50 + "\n\n")
        f.write(f"Total variable pairs: {summary_stats['total_pairs']}\n")
        f.write(f"Mean absolute correlation: {summary_stats['mean_abs_corr']:.3f}\n")
        f.write(f"Median absolute correlation: {summary_stats['median_abs_corr']:.3f}\n")
        f.write(f"Strong correlations (|r| > 0.7): {summary_stats['strong_correlations']}\n")
        f.write(f"Moderate correlations (0.5 < |r| <= 0.7): {summary_stats['moderate_correlations']}\n")
        f.write(f"Weak correlations (0.3 < |r| <= 0.5): {summary_stats['weak_correlations']}\n")
        f.write(f"Very weak correlations (|r| <= 0.3): {summary_stats['very_weak_correlations']}\n")
    
    print("✓ Summary statistics saved to correlation_summary.txt")

def main():
    """
    Main function to execute correlation analysis
    """
    print("=" * 80)
    print("STEP 3: CORRELATION ANALYSIS")
    print("=" * 80)
    
    # Load dataset
    print("\n1. Loading dataset...")
    df = load_dataset()
    
    # Calculate correlation matrix
    print("\n2. Calculating correlation matrix...")
    correlation_matrix = calculate_full_correlation_matrix(df)
    
    # Validate correlation matrix
    print("\n3. Validating correlation matrix...")
    validate_correlation_matrix(correlation_matrix)
    
    # Create main correlation heatmap
    print("\n4. Creating main correlation heatmap...")
    create_correlation_heatmap(correlation_matrix)
    
    # Analyze key correlations
    print("\n5. Analyzing key correlations...")
    summary_stats = analyze_key_correlations(correlation_matrix)
    
    # Create focused correlation plots
    print("\n6. Creating focused correlation plots...")
    create_focused_correlation_plots(correlation_matrix)
    
    # Save data
    print("\n7. Saving correlation data...")
    save_correlation_data(correlation_matrix, summary_stats)
    
    print("\n" + "=" * 80)
    print("CORRELATION ANALYSIS COMPLETED")
    print("=" * 80)
    
    return correlation_matrix, summary_stats

if __name__ == "__main__":
    correlation_matrix, summary_stats = main()
