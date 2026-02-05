"""
Step 1: Dataset Preparation for Nyamagabe Irish Potato Farming Analysis
Generating synthetic dataset with soil parameters, weather parameters, and target variables
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

def generate_synthetic_dataset(n_samples=1000, random_state=42):
    """
    Generate comprehensive synthetic dataset for agricultural analysis
    """
    np.random.seed(random_state)
    
    # Soil Parameters
    data = {
        # Soil nutrients (mg/kg)
        'nitrogen': np.random.normal(45, 15, n_samples),  # Total N
        'phosphorus': np.random.normal(25, 8, n_samples),  # Available P
        'potassium': np.random.normal(180, 40, n_samples),  # Exchangeable K
        'calcium': np.random.normal(1200, 300, n_samples),  # Exchangeable Ca
        'magnesium': np.random.normal(200, 50, n_samples),  # Exchangeable Mg
        
        # Soil chemical properties
        'ph': np.random.normal(5.8, 0.8, n_samples),  # Soil pH (acidic to neutral)
        'organic_carbon': np.random.normal(2.5, 0.8, n_samples),  # Organic carbon %
        'organic_matter': np.random.normal(4.3, 1.4, n_samples),  # Organic matter %
        'cec': np.random.normal(25, 8, n_samples),  # Cation exchange capacity (cmol/kg)
        'electrical_conductivity': np.random.normal(0.8, 0.3, n_samples),  # EC (dS/m)
        
        # Soil physical properties
        'sand_percentage': np.random.normal(35, 10, n_samples),  # Sand %
        'silt_percentage': np.random.normal(45, 8, n_samples),  # Silt %
        'clay_percentage': np.random.normal(20, 6, n_samples),  # Clay %
        'bulk_density': np.random.normal(1.35, 0.15, n_samples),  # g/cm³
        'soil_moisture': np.random.normal(25, 8, n_samples),  # Volumetric moisture %
        'water_holding_capacity': np.random.normal(35, 10, n_samples),  # %
        
        # Weather Parameters (growing season averages)
        'rainfall': np.random.normal(850, 200, n_samples),  # mm/season
        'temperature_avg': np.random.normal(16.5, 2.5, n_samples),  # °C
        'temperature_max': np.random.normal(22.0, 3.0, n_samples),  # °C
        'temperature_min': np.random.normal(11.0, 2.0, n_samples),  # °C
        'humidity': np.random.normal(75, 12, n_samples),  # %
        'solar_radiation': np.random.normal(18.5, 3.5, n_samples),  # MJ/m²/day
        'wind_speed': np.random.normal(3.2, 1.0, n_samples),  # m/s
        'evapotranspiration': np.random.normal(450, 80, n_samples),  # mm/season
    }
    
    df = pd.DataFrame(data)
    
    # Ensure soil texture percentages sum to 100%
    total_texture = df['sand_percentage'] + df['silt_percentage'] + df['clay_percentage']
    df['sand_percentage'] = df['sand_percentage'] / total_texture * 100
    df['silt_percentage'] = df['silt_percentage'] / total_texture * 100
    df['clay_percentage'] = df['clay_percentage'] / total_texture * 100
    
    # Generate target variables with realistic relationships
    
    # Base yield calculation (kg/ha)
    # Irish potatoes typically yield 10-25 tons/ha in Rwanda
    yield_base = 12000  # Lower base yield for more variation
    
    # Positive factors for yield
    yield_factors = (
        df['nitrogen'] * 80 +  # N is crucial for yield
        df['phosphorus'] * 120 +  # P important for tuber development
        df['potassium'] * 15 +  # K for tuber quality
        df['organic_matter'] * 400 +  # Organic matter improves soil health
        df['rainfall'] * 5 +  # Adequate rainfall
        df['solar_radiation'] * 200 +  # Photosynthesis
        np.maximum(0, (df['ph'] - 5.5)) * 800  # Optimal pH
    )
    
    # Negative factors for yield
    yield_negative = (
        np.maximum(0, (df['temperature_avg'] - 20) * 300) +  # Too hot
        np.maximum(0, (15 - df['temperature_avg'])) * 200 +  # Too cold
        np.maximum(0, (df['electrical_conductivity'] - 1.2)) * 1500 +  # Salinity stress
        np.maximum(0, (df['bulk_density'] - 1.4)) * 2000  # Compaction
    )
    
    df['yield_kg_ha'] = yield_base + yield_factors - yield_negative + np.random.normal(0, 2500, n_samples)
    df['yield_kg_ha'] = np.maximum(df['yield_kg_ha'], 8000)  # Minimum realistic yield
    df['yield_kg_ha'] = np.minimum(df['yield_kg_ha'], 28000)  # Maximum realistic yield
    
    # CO2 emissions (kg CO2/ha/season)
    # Based on soil respiration, organic matter decomposition, and management practices
    co2_base = 2000  # Base CO2 emissions
    
    co2_factors = (
        df['organic_carbon'] * 800 +  # Organic matter decomposition
        df['temperature_avg'] * 150 +  # Temperature-driven respiration
        df['soil_moisture'] * 30 +  # Moisture affects microbial activity
        df['nitrogen'] * 20  # N fertilization stimulates respiration
    )
    
    df['co2_emissions'] = co2_base + co2_factors + np.random.normal(0, 300, n_samples)
    df['co2_emissions'] = np.maximum(df['co2_emissions'], 1000)
    
    # N2O emissions (kg N2O/ha/season)
    # Primarily from nitrogen fertilization and soil conditions
    n2o_base = 1.5  # Base N2O emissions
    
    n2o_factors = (
        df['nitrogen'] * 0.08 +  # Direct N2O from N fertilizer
        df['soil_moisture'] * 0.02 +  # Denitrification favored by moisture
        df['organic_carbon'] * 0.3 +  # Carbon availability
        np.maximum(0, (df['temperature_avg'] - 15) * 0.1)  # Temperature effect
    )
    
    df['n2o_emissions'] = n2o_base + n2o_factors + np.random.normal(0, 0.3, n_samples)
    df['n2o_emissions'] = np.maximum(df['n2o_emissions'], 0.5)
    
    # CH4 emissions (kg CH4/ha/season)
    # Generally low for well-drained upland soils like potato fields
    ch4_base = 0.8  # Base CH4 emissions
    
    ch4_factors = (
        np.maximum(0, (df['soil_moisture'] - 30) * 0.05) +  # Waterlogged conditions
        df['organic_carbon'] * 0.1 +  # Substrate availability
        df['clay_percentage'] * 0.01  # Clay can trap methane
    )
    
    df['ch4_emissions'] = ch4_base + ch4_factors + np.random.normal(0, 0.2, n_samples)
    df['ch4_emissions'] = np.maximum(df['ch4_emissions'], 0.1)
    
    # GHG equivalent emissions (kg CO2-eq/ha/season)
    # Using IPCC conversion factors: N2O = 298, CH4 = 28
    df['ghg_equivalent'] = (
        df['co2_emissions'] + 
        df['n2o_emissions'] * 298 + 
        df['ch4_emissions'] * 28
    )
    
    return df

def preprocess_dataset(df):
    """
    Clean, preprocess, and normalize the dataset
    """
    # Make a copy to avoid modifying original
    df_processed = df.copy()
    
    # Check for missing values
    print("Missing values before preprocessing:")
    print(df_processed.isnull().sum())
    
    # Handle any negative values that don't make sense
    negative_columns = ['nitrogen', 'phosphorus', 'potassium', 'calcium', 'magnesium',
                       'organic_carbon', 'organic_matter', 'cec', 'sand_percentage',
                       'silt_percentage', 'clay_percentage', 'bulk_density',
                       'soil_moisture', 'water_holding_capacity', 'rainfall',
                       'humidity', 'solar_radiation', 'wind_speed', 'evapotranspiration',
                       'yield_kg_ha', 'co2_emissions', 'n2o_emissions', 'ch4_emissions',
                       'ghg_equivalent']
    
    for col in negative_columns:
        if col in df_processed.columns:
            df_processed[col] = np.maximum(df_processed[col], 0)
    
    # Handle pH values (should be between 3 and 9 for agricultural soils)
    df_processed['ph'] = np.clip(df_processed['ph'], 3.0, 9.0)
    
    # Handle temperature ranges (realistic for Nyamagabe region)
    df_processed['temperature_avg'] = np.clip(df_processed['temperature_avg'], 8.0, 25.0)
    df_processed['temperature_max'] = np.clip(df_processed['temperature_max'], 12.0, 30.0)
    df_processed['temperature_min'] = np.clip(df_processed['temperature_min'], 5.0, 20.0)
    
    # Handle percentages (should be 0-100)
    percentage_columns = ['sand_percentage', 'silt_percentage', 'clay_percentage', 
                         'soil_moisture', 'water_holding_capacity', 'humidity']
    for col in percentage_columns:
        if col in df_processed.columns:
            df_processed[col] = np.clip(df_processed[col], 0, 100)
    
    # Handle outliers using IQR method for key variables (but keep realistic yield variation)
    key_variables = ['co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']
    
    for var in key_variables:
        Q1 = df_processed[var].quantile(0.25)
        Q3 = df_processed[var].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df_processed[var] = np.clip(df_processed[var], lower_bound, upper_bound)
    
    # For yield, use milder outlier removal to preserve natural variation
    Q1 = df_processed['yield_kg_ha'].quantile(0.05)  # Use 5th and 95th percentiles
    Q3 = df_processed['yield_kg_ha'].quantile(0.95)
    df_processed['yield_kg_ha'] = np.clip(df_processed['yield_kg_ha'], Q1, Q3)
    
    print(f"\nDataset shape after preprocessing: {df_processed.shape}")
    print(f"Missing values after preprocessing: {df_processed.isnull().sum().sum()}")
    
    return df_processed

def normalize_features(df, target_columns):
    """
    Normalize features using StandardScaler
    """
    # Separate features and targets
    feature_columns = [col for col in df.columns if col not in target_columns]
    
    # Initialize scaler
    scaler = StandardScaler()
    
    # Fit and transform features
    df_normalized = df.copy()
    df_normalized[feature_columns] = scaler.fit_transform(df[feature_columns])
    
    # Store scaler for later use
    scaler_info = {
        'scaler': scaler,
        'feature_columns': feature_columns,
        'target_columns': target_columns
    }
    
    return df_normalized, scaler_info

def save_dataset(df, filename='nyamagabe_potato_dataset.csv'):
    """
    Save dataset to CSV file
    """
    df.to_csv(filename, index=False)
    print(f"Dataset saved to {filename}")
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

def main():
    """
    Main function to execute dataset preparation
    """
    print("=" * 60)
    print("STEP 1: DATASET PREPARATION")
    print("=" * 60)
    
    # Generate synthetic dataset
    print("\n1. Generating synthetic dataset...")
    df = generate_synthetic_dataset(n_samples=1000, random_state=42)
    print(f"Generated dataset with {df.shape[0]} samples and {df.shape[1]} columns")
    
    # Display basic statistics
    print("\n2. Dataset summary statistics:")
    print(df.describe().round(2))
    
    # Preprocess dataset
    print("\n3. Preprocessing dataset...")
    df_processed = preprocess_dataset(df)
    
    # Define target columns
    target_columns = ['yield_kg_ha', 'co2_emissions', 'n2o_emissions', 'ch4_emissions', 'ghg_equivalent']
    
    # Normalize features
    print("\n4. Normalizing features...")
    df_normalized, scaler_info = normalize_features(df_processed, target_columns)
    
    # Save datasets
    print("\n5. Saving datasets...")
    save_dataset(df_processed, 'nyamagabe_potato_dataset_raw.csv')
    save_dataset(df_normalized, 'nyamagabe_potato_dataset_normalized.csv')
    
    # Save scaler information
    import pickle
    with open('scaler_info.pkl', 'wb') as f:
        pickle.dump(scaler_info, f)
    print("Scaler information saved to scaler_info.pkl")
    
    # Display correlation with targets
    print("\n6. Correlation with target variables:")
    correlations = df_processed[target_columns].corrwith(df_processed.drop(target_columns, axis=1), axis=0)
    print(correlations.round(3))
    
    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 60)
    
    return df_processed, df_normalized, scaler_info

if __name__ == "__main__":
    df_processed, df_normalized, scaler_info = main()
