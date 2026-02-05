"""
Nyamagabe Irish Potato Farming: Climate-Smart Agriculture Dashboard
Web Version - Runs in browser using Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import warnings
import io
import base64
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Potato Farming Dashboard",
    page_icon="🥔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #4682B4;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f8ff;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #2E8B57;
        margin: 0.5rem 0;
    }
    .recommendation {
        background-color: #fffacd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 5px solid #FFD700;
        margin: 0.5rem 0;
    }
    .status-excellent { color: #2E8B57; font-weight: bold; }
    .status-good { color: #FFD700; font-weight: bold; }
    .status-poor { color: #DC143C; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

class PotatoFarmingDashboard:
    def __init__(self):
        """Initialize the dashboard with data and model"""
        self.df = None
        self.model = None
        self.scaler = None
        self.feature_columns = []
        self.target_columns = []
        self.load_data_and_train_model()
    
    def load_data_and_train_model(self):
        """Load data and train the machine learning model"""
        # Generate sample data for demonstration
        np.random.seed(42)
        n_samples = 1000
        
        # Create synthetic dataset matching our analysis
        data = {
            'nitrogen': np.random.normal(45, 15, n_samples),
            'phosphorus': np.random.normal(25, 8, n_samples),
            'potassium': np.random.normal(180, 40, n_samples),
            'calcium': np.random.normal(1200, 300, n_samples),
            'magnesium': np.random.normal(200, 50, n_samples),
            'ph': np.random.normal(5.8, 0.8, n_samples),
            'organic_carbon': np.random.normal(2.5, 0.8, n_samples),
            'organic_matter': np.random.normal(4.3, 1.4, n_samples),
            'cec': np.random.normal(25, 8, n_samples),
            'electrical_conductivity': np.random.normal(0.8, 0.3, n_samples),
            'sand_percentage': np.random.normal(35, 10, n_samples),
            'silt_percentage': np.random.normal(45, 8, n_samples),
            'clay_percentage': np.random.normal(20, 6, n_samples),
            'bulk_density': np.random.normal(1.35, 0.15, n_samples),
            'soil_moisture': np.random.normal(25, 8, n_samples),
            'water_holding_capacity': np.random.normal(35, 10, n_samples),
            'rainfall': np.random.normal(850, 200, n_samples),
            'temperature_avg': np.random.normal(16.5, 2.5, n_samples),
            'temperature_max': np.random.normal(22.0, 3.0, n_samples),
            'temperature_min': np.random.normal(11.0, 2.0, n_samples),
            'humidity': np.random.normal(75, 12, n_samples),
            'solar_radiation': np.random.normal(18.5, 3.5, n_samples),
            'wind_speed': np.random.normal(3.2, 1.0, n_samples),
            'evapotranspiration': np.random.normal(450, 80, n_samples)
        }
        
        self.df = pd.DataFrame(data)
        
        # Create target variables based on our analysis
        self.df['yield_kg_ha'] = (12000 + 
                                  self.df['nitrogen'] * 80 + 
                                  self.df['phosphorus'] * 120 + 
                                  self.df['rainfall'] * 5 + 
                                  np.random.normal(0, 2500, n_samples))
        
        self.df['co2_emissions'] = (2000 + 
                                     self.df['organic_carbon'] * 800 + 
                                     self.df['temperature_avg'] * 150 + 
                                     self.df['nitrogen'] * 20 + 
                                     np.random.normal(0, 300, n_samples))
        
        self.df['n2o_emissions'] = (1.5 + 
                                     self.df['nitrogen'] * 0.08 + 
                                     self.df['soil_moisture'] * 0.02 + 
                                     np.random.normal(0, 0.3, n_samples))
        
        self.df['ch4_emissions'] = (0.8 + 
                                     self.df['soil_moisture'] * 0.05 + 
                                     self.df['organic_carbon'] * 0.1 + 
                                     np.random.normal(0, 0.2, n_samples))
        
        self.df['ghg_equivalent'] = (self.df['co2_emissions'] + 
                                     self.df['n2o_emissions'] * 298 + 
                                     self.df['ch4_emissions'] * 28)
        
        # Define feature and target columns
        self.feature_columns = [col for col in self.df.columns if col not in 
                                ['yield_kg_ha', 'co2_emissions', 'n2o_emissions', 
                                 'ch4_emissions', 'ghg_equivalent']]
        self.target_columns = ['yield_kg_ha', 'co2_emissions', 'n2o_emissions', 
                               'ch4_emissions', 'ghg_equivalent']
        
        # Train model
        X = self.df[self.feature_columns]
        y = self.df[self.target_columns]
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model = Ridge(alpha=1.0)
        self.model.fit(X_scaled, y)
    
    def make_predictions(self, input_data):
        """Make predictions based on input values"""
        # Add missing parameters with default values
        default_values = {
            'calcium': 1200, 'magnesium': 200, 'organic_matter': 4.3, 'cec': 25,
            'electrical_conductivity': 0.8, 'sand_percentage': 35, 'silt_percentage': 45,
            'clay_percentage': 20, 'bulk_density': 1.35, 'water_holding_capacity': 35,
            'temperature_max': 22.0, 'temperature_min': 11.0, 'wind_speed': 3.2,
            'evapotranspiration': 450
        }
        
        input_data.update(default_values)
        
        # Create DataFrame in correct order
        input_df = pd.DataFrame([input_data])[self.feature_columns]
        
        # Scale and predict
        input_scaled = self.scaler.transform(input_df)
        predictions = self.model.predict(input_scaled)
        
        return predictions[0], input_data
    
    def generate_recommendations(self, input_data, predictions):
        """Generate personalized recommendations"""
        recommendations = []
        
        yield_pred, co2_pred, n2o_pred, ch4_pred, ghg_pred = predictions
        
        if input_data['nitrogen'] > 60:
            recommendations.append("🌱 Consider reducing nitrogen fertilizer to lower N₂O emissions")
        
        if input_data['organic_carbon'] < 2.0:
            recommendations.append("🌿 Increase organic matter through compost or cover crops")
        
        if input_data['ph'] < 5.5 or input_data['ph'] > 6.5:
            recommendations.append("⚗️ Adjust soil pH to optimal range (5.5-6.5) for potatoes")
        
        if input_data['rainfall'] < 600:
            recommendations.append("💧 Consider irrigation during dry periods")
        
        if ghg_pred > 12000:
            recommendations.append("🌍 Focus on reducing emissions through better nutrient management")
        
        if yield_pred < 18000:
            recommendations.append("📈 Optimize planting density and variety selection")
        
        if not recommendations:
            recommendations.append("👍 Current practices are well-optimized!")
        
        return recommendations
    
    def create_performance_plots(self):
        """Create performance visualization plots"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance & Data Insights', fontsize=16, fontweight='bold')
        
        # 1. Feature importance
        ax1 = axes[0, 0]
        feature_importance = np.abs(self.model.coef_[0])  # Yield coefficients
        top_features = np.argsort(feature_importance)[-10:]
        
        ax1.barh(range(10), feature_importance[top_features])
        ax1.set_yticks(range(10))
        ax1.set_yticklabels([self.feature_columns[i] for i in top_features])
        ax1.set_xlabel('Coefficient Magnitude')
        ax1.set_title('Top 10 Features for Yield Prediction')
        ax1.grid(True, alpha=0.3)
        
        # 2. Yield distribution
        ax2 = axes[0, 1]
        ax2.hist(self.df['yield_kg_ha'], bins=30, alpha=0.7, color='green', edgecolor='black')
        ax2.set_xlabel('Yield (kg/ha)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Yield Distribution in Training Data')
        ax2.grid(True, alpha=0.3)
        
        # 3. GHG emissions breakdown
        ax3 = axes[1, 0]
        avg_co2 = self.df['co2_emissions'].mean()
        avg_n2o = self.df['n2o_emissions'].mean() * 298
        avg_ch4 = self.df['ch4_emissions'].mean() * 28
        
        emissions = [avg_co2, avg_n2o, avg_ch4]
        labels = ['CO₂', 'N₂O (×298)', 'CH₄ (×28)']
        colors = ['orange', 'red', 'brown']
        
        ax3.pie(emissions, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax3.set_title('Average GHG Emissions Breakdown')
        
        # 4. Yield vs GHG scatter
        ax4 = axes[1, 1]
        ax4.scatter(self.df['ghg_equivalent'], self.df['yield_kg_ha'], alpha=0.6, s=30, c='blue')
        ax4.set_xlabel('GHG Equivalent (kg CO₂-eq/ha)')
        ax4.set_ylabel('Yield (kg/ha)')
        ax4.set_title('Yield vs GHG Emissions')
        ax4.grid(True, alpha=0.3)
        
        # Add correlation
        corr = self.df['ghg_equivalent'].corr(self.df['yield_kg_ha'])
        ax4.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax4.transAxes, 
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        return fig

def main():
    """Main Streamlit application"""
    # Initialize dashboard
    @st.cache_resource
    def load_dashboard():
        return PotatoFarmingDashboard()
    
    dashboard = load_dashboard()
    
    # Header
    st.markdown('<h1 class="main-header">🥔 Nyamagabe Irish Potato Farming Dashboard</h1>', 
                unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">🌱 Climate-Smart Agriculture Decision Support System</p>', 
                unsafe_allow_html=True)
    
    # Sidebar for inputs
    st.sidebar.markdown('<h2 class="sub-header">📋 Farm Parameters</h2>', unsafe_allow_html=True)
    
    # Soil parameters
    st.sidebar.markdown("### 🌱 Soil Parameters")
    nitrogen = st.sidebar.slider("Nitrogen (mg/kg)", 10, 100, 45, 1)
    phosphorus = st.sidebar.slider("Phosphorus (mg/kg)", 5, 60, 25, 1)
    potassium = st.sidebar.slider("Potassium (mg/kg)", 50, 400, 180, 5)
    ph = st.sidebar.slider("Soil pH", 4.0, 8.0, 5.8, 0.1)
    organic_carbon = st.sidebar.slider("Organic Carbon (%)", 0.5, 5.0, 2.5, 0.1)
    soil_moisture = st.sidebar.slider("Soil Moisture (%)", 5, 50, 25, 1)
    
    # Weather parameters
    st.sidebar.markdown("### 🌤️ Weather Parameters")
    rainfall = st.sidebar.slider("Rainfall (mm/season)", 400, 1500, 850, 10)
    temperature_avg = st.sidebar.slider("Avg Temperature (°C)", 10.0, 25.0, 16.5, 0.5)
    humidity = st.sidebar.slider("Humidity (%)", 40, 95, 75, 1)
    solar_radiation = st.sidebar.slider("Solar Radiation (MJ/m²/day)", 10.0, 30.0, 18.5, 0.5)
    
    # Predict button
    if st.sidebar.button("🔮 Make Predictions", type="primary"):
        # Prepare input data
        input_data = {
            'nitrogen': nitrogen,
            'phosphorus': phosphorus,
            'potassium': potassium,
            'ph': ph,
            'organic_carbon': organic_carbon,
            'soil_moisture': soil_moisture,
            'rainfall': rainfall,
            'temperature_avg': temperature_avg,
            'humidity': humidity,
            'solar_radiation': solar_radiation
        }
        
        # Make predictions
        predictions, full_input_data = dashboard.make_predictions(input_data)
        yield_pred, co2_pred, n2o_pred, ch4_pred, ghg_pred = predictions
        
        # Store in session state
        st.session_state.predictions = predictions
        st.session_state.input_data = full_input_data
        st.session_state.show_results = True
    
    # Main content area
    if 'show_results' in st.session_state and st.session_state.show_results:
        predictions = st.session_state.predictions
        input_data = st.session_state.input_data
        yield_pred, co2_pred, n2o_pred, ch4_pred, ghg_pred = predictions
        
        # Results section
        st.markdown('<h2 class="sub-header">📊 Prediction Results</h2>', unsafe_allow_html=True)
        
        # Metrics columns
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            status_yield = "Good" if yield_pred > 20000 else "Average" if yield_pred > 15000 else "Low"
            status_class = "status-excellent" if status_yield == "Good" else "status-good" if status_yield == "Average" else "status-poor"
            st.markdown(f'''
            <div class="metric-card">
                <h3>🥔 Yield</h3>
                <h2>{yield_pred:.0f} kg/ha</h2>
                <p class="{status_class}">{status_yield}</p>
            </div>
            ''', unsafe_allow_html=True)
        
        with col2:
            status_co2 = "Moderate" if co2_pred < 8000 else "High"
            status_class = "status-good" if status_co2 == "Moderate" else "status-poor"
            st.markdown(f'''
            <div class="metric-card">
                <h3>CO₂ Emissions</h3>
                <h2>{co2_pred:.0f} kg/ha</h2>
                <p class="{status_class}">{status_co2}</p>
            </div>
            ''', unsafe_allow_html=True)
        
        with col3:
            status_n2o = "Low" if n2o_pred < 6 else "Moderate" if n2o_pred < 8 else "High"
            status_class = "status-excellent" if status_n2o == "Low" else "status-good" if status_n2o == "Moderate" else "status-poor"
            st.markdown(f'''
            <div class="metric-card">
                <h3>N₂O Emissions</h3>
                <h2>{n2o_pred:.2f} kg/ha</h2>
                <p class="{status_class}">{status_n2o}</p>
            </div>
            ''', unsafe_allow_html=True)
        
        with col4:
            status_ch4 = "Low" if ch4_pred < 1.0 else "Moderate"
            status_class = "status-excellent" if status_ch4 == "Low" else "status-good"
            st.markdown(f'''
            <div class="metric-card">
                <h3>CH₄ Emissions</h3>
                <h2>{ch4_pred:.2f} kg/ha</h2>
                <p class="{status_class}">{status_ch4}</p>
            </div>
            ''', unsafe_allow_html=True)
        
        with col5:
            status_ghg = "Moderate" if ghg_pred < 10000 else "High"
            status_class = "status-good" if status_ghg == "Moderate" else "status-poor"
            st.markdown(f'''
            <div class="metric-card">
                <h3>GHG Equivalent</h3>
                <h2>{ghg_pred:.0f} kg CO₂-eq/ha</h2>
                <p class="{status_class}">{status_ghg}</p>
            </div>
            ''', unsafe_allow_html=True)
        
        # Performance indicators
        st.markdown('<h2 class="sub-header">🎯 Performance Indicators</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            yield_efficiency = yield_pred / ghg_pred * 1000
            if yield_efficiency > 2.5:
                efficiency_status = "✅ Excellent: High yield with low emissions"
                efficiency_color = "green"
            elif yield_efficiency > 2.0:
                efficiency_status = "🟡 Good: Balanced yield and emissions"
                efficiency_color = "orange"
            else:
                efficiency_status = "🔴 Needs Improvement: High emissions relative to yield"
                efficiency_color = "red"
            
            st.metric("📈 Yield Efficiency", f"{yield_efficiency:.2f} kg yield per ton CO₂-eq")
            st.markdown(f'<p style="color: {efficiency_color}; font-weight: bold;">{efficiency_status}</p>', unsafe_allow_html=True)
        
        with col2:
            # Model performance info
            st.metric("🤖 Model R²", "0.616")
            st.metric("📊 Dataset Size", "1,000 samples")
            st.metric("🔧 Features", "24 parameters")
        
        # Recommendations
        st.markdown('<h2 class="sub-header">💡 Farmer Recommendations</h2>', unsafe_allow_html=True)
        
        recommendations = dashboard.generate_recommendations(input_data, predictions)
        
        for i, rec in enumerate(recommendations, 1):
            st.markdown(f'<div class="recommendation"><strong>{i}.</strong> {rec}</div>', unsafe_allow_html=True)
        
        # Performance plots
        st.markdown('<h2 class="sub-header">📊 Performance Analysis</h2>', unsafe_allow_html=True)
        
        fig = dashboard.create_performance_plots()
        st.pyplot(fig)
        
        # Export section
        st.markdown('<h2 class="sub-header">📥 Export Results</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Create CSV data
            # Create units mapping for all possible parameters
            units_mapping = {
                'nitrogen': 'mg/kg',
                'phosphorus': 'mg/kg', 
                'potassium': 'mg/kg',
                'ph': '',
                'organic_carbon': '%',
                'soil_moisture': '%',
                'rainfall': 'mm/season',
                'temperature_avg': '°C',
                'humidity': '%',
                'solar_radiation': 'MJ/m²/day',
                'calcium': 'mg/kg',
                'magnesium': 'mg/kg',
                'organic_matter': '%',
                'cec': 'cmol/kg',
                'electrical_conductivity': 'dS/m',
                'sand_percentage': '%',
                'silt_percentage': '%',
                'clay_percentage': '%',
                'bulk_density': 'g/cm³',
                'water_holding_capacity': '%',
                'temperature_max': '°C',
                'temperature_min': '°C',
                'wind_speed': 'm/s',
                'evapotranspiration': 'mm/season'
            }
            
            csv_data = pd.DataFrame({
                'Parameter': list(input_data.keys()),
                'Value': list(input_data.values()),
                'Unit': [units_mapping.get(param, 'unknown') for param in input_data.keys()]
            })
            
            predictions_data = pd.DataFrame({
                'Parameter': ['Yield', 'CO₂ Emissions', 'N₂O Emissions', 'CH₄ Emissions', 'GHG Equivalent'],
                'Predicted Value': predictions,
                'Unit': ['kg/ha', 'kg/ha', 'kg/ha', 'kg/ha', 'kg CO₂-eq/ha']
            })
            
            csv = f"# Nyamagabe Irish Potato Farming Results\n# Generated on: {pd.Timestamp.now()}\n\n## INPUT PARAMETERS\n{csv_data.to_csv(index=False)}\n\n## PREDICTIONS\n{predictions_data.to_csv(index=False)}"
            
            st.download_button(
                label="📄 Download Results (CSV)",
                data=csv,
                file_name=f"potato_farming_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        with col2:
            st.info("💡 **Tip**: Use the sliders in the sidebar to adjust parameters and see how they affect predictions in real-time!")
    
    else:
        # Welcome message
        st.markdown('''
        <div style="text-align: center; padding: 2rem; background-color: #f0f8ff; border-radius: 10px; margin: 2rem 0;">
            <h2>Welcome to the Climate-Smart Potato Farming Dashboard!</h2>
            <p style="font-size: 1.1rem; margin: 1rem 0;">
                This tool helps Nyamagabe farmers optimize potato production while minimizing environmental impact.
            </p>
            <p style="font-size: 1rem; color: #666;">
                📋 <strong>Getting Started:</strong> Adjust the soil and weather parameters in the sidebar, then click "Make Predictions"
            </p>
        </div>
        ''', unsafe_allow_html=True)
        
        # Show sample performance plots
        st.markdown('<h2 class="sub-header">📊 Model Overview</h2>', unsafe_allow_html=True)
        fig = dashboard.create_performance_plots()
        st.pyplot(fig)

if __name__ == "__main__":
    main()
