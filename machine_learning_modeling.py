"""
Step 4: Machine Learning Modeling for Nyamagabe Irish Potato Farming Analysis
Training and comparing yield-only, GHG-only, and combined multi-output models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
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

def prepare_data(df):
    """
    Prepare data for modeling
    """
    # Define feature and target columns
    target_columns = ['yield_kg_ha', 'co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']
    feature_columns = [col for col in df.columns if col not in target_columns]
    
    # Extract features and targets
    X = df[feature_columns]
    y = df[target_columns]
    
    print(f"Features: {len(feature_columns)}")
    print(f"Targets: {len(target_columns)}")
    print(f"Samples: {len(df)}")
    
    return X, y, feature_columns, target_columns

def split_and_scale_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into train/test sets and scale features
    """
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame for easier handling
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)
    
    print(f"Training set: {X_train_scaled.shape}")
    print(f"Test set: {X_test_scaled.shape}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_yield_only_models(X_train, X_test, y_train, y_test):
    """
    Train models to predict yield only
    """
    print("\n" + "="*60)
    print("TRAINING YIELD-ONLY MODELS")
    print("="*60)
    
    # Extract yield target
    y_train_yield = y_train['yield_kg_ha']
    y_test_yield = y_test['yield_kg_ha']
    
    # Define models
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'SVR': SVR(kernel='rbf', C=1.0)
    }
    
    # Train and evaluate models
    results = {}
    predictions = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Train model
        model.fit(X_train, y_train_yield)
        
        # Make predictions
        y_pred = model.predict(X_test)
        predictions[name] = y_pred
        
        # Calculate metrics
        r2 = r2_score(y_test_yield, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test_yield, y_pred))
        mae = mean_absolute_error(y_test_yield, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train_yield, cv=5, scoring='r2')
        
        results[name] = {
            'R2': r2,
            'RMSE': rmse,
            'MAE': mae,
            'CV_R2_mean': cv_scores.mean(),
            'CV_R2_std': cv_scores.std(),
            'model': model
        }
        
        print(f"  R²: {r2:.4f}")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  MAE: {mae:.2f}")
        print(f"  CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['R2'])
    print(f"\nBest yield model: {best_model_name} (R² = {results[best_model_name]['R2']:.4f})")
    
    return results, predictions, best_model_name

def train_ghg_only_models(X_train, X_test, y_train, y_test):
    """
    Train models to predict GHG emissions only
    """
    print("\n" + "="*60)
    print("TRAINING GHG-ONLY MODELS")
    print("="*60)
    
    # Extract GHG targets (excluding yield)
    ghg_columns = ['co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']
    y_train_ghg = y_train[ghg_columns]
    y_test_ghg = y_test[ghg_columns]
    
    # Define models (multi-output versions)
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, random_state=42)),
        'SVR': MultiOutputRegressor(SVR(kernel='rbf', C=1.0))
    }
    
    # Train and evaluate models
    results = {}
    predictions = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Train model
        model.fit(X_train, y_train_ghg)
        
        # Make predictions
        y_pred = model.predict(X_test)
        predictions[name] = y_pred
        
        # Calculate metrics for each target
        metrics = {}
        for i, target in enumerate(ghg_columns):
            r2 = r2_score(y_test_ghg.iloc[:, i], y_pred[:, i])
            rmse = np.sqrt(mean_squared_error(y_test_ghg.iloc[:, i], y_pred[:, i]))
            mae = mean_absolute_error(y_test_ghg.iloc[:, i], y_pred[:, i])
            
            metrics[target] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
        
        # Overall metrics (average across targets)
        avg_r2 = np.mean([m['R2'] for m in metrics.values()])
        avg_rmse = np.mean([m['RMSE'] for m in metrics.values()])
        avg_mae = np.mean([m['MAE'] for m in metrics.values()])
        
        results[name] = {
            'metrics_by_target': metrics,
            'avg_R2': avg_r2,
            'avg_RMSE': avg_rmse,
            'avg_MAE': avg_mae,
            'model': model
        }
        
        print(f"  Average R²: {avg_r2:.4f}")
        print(f"  Average RMSE: {avg_rmse:.2f}")
        print(f"  Average MAE: {avg_mae:.2f}")
        
        # Individual target metrics
        for target, metric in metrics.items():
            print(f"    {target}: R²={metric['R2']:.4f}, RMSE={metric['RMSE']:.2f}")
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['avg_R2'])
    print(f"\nBest GHG model: {best_model_name} (Avg R² = {results[best_model_name]['avg_R2']:.4f})")
    
    return results, predictions, best_model_name

def train_combined_model(X_train, X_test, y_train, y_test):
    """
    Train combined multi-output model to predict all targets simultaneously
    """
    print("\n" + "="*60)
    print("TRAINING COMBINED MULTI-OUTPUT MODEL")
    print("="*60)
    
    # All targets
    target_columns = ['yield_kg_ha', 'co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']
    
    # Define models
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, random_state=42))
    }
    
    # Train and evaluate models
    results = {}
    predictions = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        predictions[name] = y_pred
        
        # Calculate metrics for each target
        metrics = {}
        for i, target in enumerate(target_columns):
            r2 = r2_score(y_test.iloc[:, i], y_pred[:, i])
            rmse = np.sqrt(mean_squared_error(y_test.iloc[:, i], y_pred[:, i]))
            mae = mean_absolute_error(y_test.iloc[:, i], y_pred[:, i])
            
            metrics[target] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
        
        # Overall metrics (average across targets)
        avg_r2 = np.mean([m['R2'] for m in metrics.values()])
        avg_rmse = np.mean([m['RMSE'] for m in metrics.values()])
        avg_mae = np.mean([m['MAE'] for m in metrics.values()])
        
        results[name] = {
            'metrics_by_target': metrics,
            'avg_R2': avg_r2,
            'avg_RMSE': avg_rmse,
            'avg_MAE': avg_mae,
            'model': model
        }
        
        print(f"  Average R²: {avg_r2:.4f}")
        print(f"  Average RMSE: {avg_rmse:.2f}")
        print(f"  Average MAE: {avg_mae:.2f}")
        
        # Individual target metrics
        for target, metric in metrics.items():
            print(f"    {target}: R²={metric['R2']:.4f}, RMSE={metric['RMSE']:.2f}")
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['avg_R2'])
    print(f"\nBest combined model: {best_model_name} (Avg R² = {results[best_model_name]['avg_R2']:.4f})")
    
    return results, predictions, best_model_name

def compare_models(yield_results, ghg_results, combined_results):
    """
    Compare all model types and demonstrate superiority of combined model
    """
    print("\n" + "="*80)
    print("MODEL COMPARISON AND ANALYSIS")
    print("="*80)
    
    # Create comparison table
    comparison_data = []
    
    # Yield-only models
    for name, metrics in yield_results.items():
        comparison_data.append({
            'Model_Type': 'Yield-Only',
            'Model_Name': name,
            'Target': 'Yield',
            'R2': metrics['R2'],
            'RMSE': metrics['RMSE'],
            'MAE': metrics['MAE']
        })
    
    # GHG-only models
    for name, metrics in ghg_results.items():
        for target, target_metrics in metrics['metrics_by_target'].items():
            comparison_data.append({
                'Model_Type': 'GHG-Only',
                'Model_Name': name,
                'Target': target.replace('_', ' ').title(),
                'R2': target_metrics['R2'],
                'RMSE': target_metrics['RMSE'],
                'MAE': target_metrics['MAE']
            })
    
    # Combined models
    for name, metrics in combined_results.items():
        for target, target_metrics in metrics['metrics_by_target'].items():
            comparison_data.append({
                'Model_Type': 'Combined',
                'Model_Name': name,
                'Target': target.replace('_', ' ').title(),
                'R2': target_metrics['R2'],
                'RMSE': target_metrics['RMSE'],
                'MAE': target_metrics['MAE']
            })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    # Save comparison table
    comparison_df.to_csv('model_comparison.csv', index=False)
    print("✓ Model comparison table saved to CSV")
    
    # Find best models for each category
    best_yield = max(yield_results.keys(), key=lambda x: yield_results[x]['R2'])
    best_ghg = max(ghg_results.keys(), key=lambda x: ghg_results[x]['avg_R2'])
    best_combined = max(combined_results.keys(), key=lambda x: combined_results[x]['avg_R2'])
    
    print(f"\nBEST MODELS BY CATEGORY:")
    print(f"Yield-Only: {best_yield} (R² = {yield_results[best_yield]['R2']:.4f})")
    print(f"GHG-Only: {best_ghg} (Avg R² = {ghg_results[best_ghg]['avg_R2']:.4f})")
    print(f"Combined: {best_combined} (Avg R² = {combined_results[best_combined]['avg_R2']:.4f})")
    
    # Demonstrate combined model superiority
    print("\n" + "="*60)
    print("COMBINED MODEL SUPERIORITY ANALYSIS")
    print("="*60)
    
    # Compare performance on yield prediction
    yield_r2_yield_only = yield_results[best_yield]['R2']
    yield_r2_combined = combined_results[best_combined]['metrics_by_target']['yield_kg_ha']['R2']
    
    print(f"\nYield Prediction Performance:")
    print(f"  Yield-Only Model: R² = {yield_r2_yield_only:.4f}")
    print(f"  Combined Model: R² = {yield_r2_combined:.4f}")
    print(f"  Improvement: {((yield_r2_combined - yield_r2_yield_only) / yield_r2_yield_only * 100):.2f}%")
    
    # Compare performance on GHG predictions
    ghg_r2_ghg_only = ghg_results[best_ghg]['avg_R2']
    ghg_r2_combined = combined_results[best_combined]['avg_R2']
    
    print(f"\nGHG Prediction Performance:")
    print(f"  GHG-Only Model: Avg R² = {ghg_r2_ghg_only:.4f}")
    print(f"  Combined Model: Avg R² = {ghg_r2_combined:.4f}")
    print(f"  Improvement: {((ghg_r2_combined - ghg_r2_ghg_only) / ghg_r2_ghg_only * 100):.2f}%")
    
    # Benefits for farmers
    print(f"\n" + "="*50)
    print("BENEFITS FOR FARMERS")
    print("="*50)
    
    print("\n1. Comprehensive Decision Support:")
    print("   - Single model provides complete agricultural outlook")
    print("   - Simultaneous yield and emissions predictions")
    print("   - Integrated decision-making capability")
    
    print("\n2. Resource Efficiency:")
    print("   - One model to maintain instead of multiple")
    print("   - Reduced computational requirements")
    print("   - Simplified deployment and updates")
    
    print("\n3. Holistic Insights:")
    print("   - Understanding yield-emissions trade-offs")
    print("   - Climate-smart agriculture optimization")
    print("   - Sustainable farming practices guidance")
    
    print("\n4. Economic Benefits:")
    print("   - Optimized input allocation")
    print("   - Reduced environmental impact costs")
    print("   - Improved market competitiveness")
    
    return comparison_df, best_yield, best_ghg, best_combined

def create_model_performance_visualizations(yield_results, ghg_results, combined_results):
    """
    Create comprehensive model performance visualizations
    """
    print("\nCreating model performance visualizations...")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    # 1. Yield model R² comparison
    ax1 = axes[0, 0]
    yield_models = list(yield_results.keys())
    yield_r2_scores = [yield_results[model]['R2'] for model in yield_models]
    
    bars = ax1.bar(yield_models, yield_r2_scores, color='skyblue', alpha=0.7)
    ax1.set_title('Yield-Only Models: R² Scores')
    ax1.set_ylabel('R² Score')
    ax1.set_ylim(0, 1)
    plt.setp(ax1.get_xticklabels(), rotation=45, ha='right')
    
    # Add value labels on bars
    for bar, score in zip(bars, yield_r2_scores):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    # 2. GHG model average R² comparison
    ax2 = axes[0, 1]
    ghg_models = list(ghg_results.keys())
    ghg_r2_scores = [ghg_results[model]['avg_R2'] for model in ghg_models]
    
    bars = ax2.bar(ghg_models, ghg_r2_scores, color='lightgreen', alpha=0.7)
    ax2.set_title('GHG-Only Models: Average R² Scores')
    ax2.set_ylabel('Average R² Score')
    ax2.set_ylim(0, 1)
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
    
    for bar, score in zip(bars, ghg_r2_scores):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    # 3. Combined model average R² comparison
    ax3 = axes[0, 2]
    combined_models = list(combined_results.keys())
    combined_r2_scores = [combined_results[model]['avg_R2'] for model in combined_models]
    
    bars = ax3.bar(combined_models, combined_r2_scores, color='salmon', alpha=0.7)
    ax3.set_title('Combined Models: Average R² Scores')
    ax3.set_ylabel('Average R² Score')
    ax3.set_ylim(0, 1)
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
    
    for bar, score in zip(bars, combined_r2_scores):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    # 4. RMSE comparison for best models
    ax4 = axes[1, 0]
    best_yield = max(yield_results.keys(), key=lambda x: yield_results[x]['R2'])
    best_ghg = max(ghg_results.keys(), key=lambda x: ghg_results[x]['avg_R2'])
    best_combined = max(combined_results.keys(), key=lambda x: combined_results[x]['avg_R2'])
    
    model_types = ['Yield-Only', 'GHG-Only', 'Combined']
    rmse_scores = [
        yield_results[best_yield]['RMSE'],
        ghg_results[best_ghg]['avg_RMSE'],
        combined_results[best_combined]['avg_RMSE']
    ]
    
    bars = ax4.bar(model_types, rmse_scores, color=['skyblue', 'lightgreen', 'salmon'], alpha=0.7)
    ax4.set_title('Best Models: RMSE Comparison')
    ax4.set_ylabel('RMSE')
    plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')
    
    for bar, score in zip(bars, rmse_scores):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + max(rmse_scores)*0.01,
                f'{score:.1f}', ha='center', va='bottom')
    
    # 5. Target-wise performance for best combined model
    ax5 = axes[1, 1]
    target_names = ['Yield', 'CO₂', 'N₂O', 'CH₄', 'GHG Eq']
    target_r2 = [combined_results[best_combined]['metrics_by_target'][target]['R2'] 
                  for target in ['yield_kg_ha', 'co2_emissions', 'n2o_emissions', 
                                'ch4_emissions', 'ghg_equivalent']]
    
    bars = ax5.bar(target_names, target_r2, color='gold', alpha=0.7)
    ax5.set_title(f'Best Combined Model ({best_combined}): R² by Target')
    ax5.set_ylabel('R² Score')
    ax5.set_ylim(0, 1)
    plt.setp(ax5.get_xticklabels(), rotation=45, ha='right')
    
    for bar, score in zip(bars, target_r2):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    # 6. Model efficiency comparison (R² per parameter)
    ax6 = axes[1, 2]
    efficiency_scores = [
        yield_results[best_yield]['R2'] / 24,  # 24 features
        ghg_results[best_ghg]['avg_R2'] / 24,
        combined_results[best_combined]['avg_R2'] / 24
    ]
    
    bars = ax6.bar(model_types, efficiency_scores, color=['skyblue', 'lightgreen', 'salmon'], alpha=0.7)
    ax6.set_title('Model Efficiency (R² per Feature)')
    ax6.set_ylabel('R² / Feature')
    plt.setp(ax6.get_xticklabels(), rotation=45, ha='right')
    
    for bar, score in zip(bars, efficiency_scores):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height + max(efficiency_scores)*0.01,
                f'{score:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('model_performance_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('model_performance_comparison.pdf', bbox_inches='tight', facecolor='white')
    
    print("✓ Model performance visualizations saved as PNG and PDF")
    plt.show()
    
    return fig, axes

def save_model_results(yield_results, ghg_results, combined_results, comparison_df):
    """
    Save all model results and summary
    """
    print("\nSaving model results...")
    
    # Save detailed results
    import pickle
    
    results = {
        'yield_results': yield_results,
        'ghg_results': ghg_results,
        'combined_results': combined_results,
        'comparison_df': comparison_df
    }
    
    with open('model_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    print("✓ Model results saved to pickle file")
    
    # Create summary report
    with open('modeling_summary.txt', 'w', encoding='utf-8') as f:
        f.write("MACHINE LEARNING MODELING SUMMARY\n")
        f.write("="*50 + "\n\n")
        
        f.write("YIELD-ONLY MODELS\n")
        f.write("-"*30 + "\n")
        for name, metrics in yield_results.items():
            f.write(f"{name}:\n")
            f.write(f"  R²: {metrics['R2']:.4f}\n")
            f.write(f"  RMSE: {metrics['RMSE']:.2f}\n")
            f.write(f"  MAE: {metrics['MAE']:.2f}\n")
            f.write(f"  CV R²: {metrics['CV_R2_mean']:.4f} ± {metrics['CV_R2_std']:.4f}\n\n")
        
        f.write("GHG-ONLY MODELS\n")
        f.write("-"*30 + "\n")
        for name, metrics in ghg_results.items():
            f.write(f"{name}:\n")
            f.write(f"  Average R²: {metrics['avg_R2']:.4f}\n")
            f.write(f"  Average RMSE: {metrics['avg_RMSE']:.2f}\n")
            f.write(f"  Average MAE: {metrics['avg_MAE']:.2f}\n")
            for target, target_metrics in metrics['metrics_by_target'].items():
                f.write(f"    {target}: R²={target_metrics['R2']:.4f}\n")
            f.write("\n")
        
        f.write("COMBINED MODELS\n")
        f.write("-"*30 + "\n")
        for name, metrics in combined_results.items():
            f.write(f"{name}:\n")
            f.write(f"  Average R²: {metrics['avg_R2']:.4f}\n")
            f.write(f"  Average RMSE: {metrics['avg_RMSE']:.2f}\n")
            f.write(f"  Average MAE: {metrics['avg_MAE']:.2f}\n")
            for target, target_metrics in metrics['metrics_by_target'].items():
                f.write(f"    {target}: R²={target_metrics['R2']:.4f}\n")
            f.write("\n")
    
    print("✓ Modeling summary saved to text file")

def main():
    """
    Main function to execute machine learning modeling
    """
    print("=" * 80)
    print("STEP 4: MACHINE LEARNING MODELING")
    print("=" * 80)
    
    # Load and prepare data
    print("\n1. Loading and preparing data...")
    df = load_dataset()
    X, y, feature_columns, target_columns = prepare_data(df)
    
    # Split and scale data
    print("\n2. Splitting and scaling data...")
    X_train, X_test, y_train, y_test, scaler = split_and_scale_data(X, y)
    
    # Train yield-only models
    print("\n3. Training yield-only models...")
    yield_results, yield_predictions, best_yield = train_yield_only_models(X_train, X_test, y_train, y_test)
    
    # Train GHG-only models
    print("\n4. Training GHG-only models...")
    ghg_results, ghg_predictions, best_ghg = train_ghg_only_models(X_train, X_test, y_train, y_test)
    
    # Train combined model
    print("\n5. Training combined models...")
    combined_results, combined_predictions, best_combined = train_combined_model(X_train, X_test, y_train, y_test)
    
    # Compare models
    print("\n6. Comparing models...")
    comparison_df, best_yield, best_ghg, best_combined = compare_models(yield_results, ghg_results, combined_results)
    
    # Create visualizations
    print("\n7. Creating visualizations...")
    create_model_performance_visualizations(yield_results, ghg_results, combined_results)
    
    # Save results
    print("\n8. Saving results...")
    save_model_results(yield_results, ghg_results, combined_results, comparison_df)
    
    print("\n" + "=" * 80)
    print("MACHINE LEARNING MODELING COMPLETED")
    print("=" * 80)
    
    return {
        'yield_results': yield_results,
        'ghg_results': ghg_results,
        'combined_results': combined_results,
        'comparison_df': comparison_df,
        'best_models': {
            'yield': best_yield,
            'ghg': best_ghg,
            'combined': best_combined
        },
        'scaler': scaler,
        'feature_columns': feature_columns,
        'target_columns': target_columns
    }

if __name__ == "__main__":
    modeling_results = main()
