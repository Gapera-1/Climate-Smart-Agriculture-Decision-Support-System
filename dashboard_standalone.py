"""
Nyamagabe Irish Potato Farming: Climate-Smart Agriculture Dashboard
Standalone Python Version - Interactive Tool for Yield and Greenhouse Gas Emissions Prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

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
        print("🔄 Loading data and training model...")
        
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
        
        print(f"✅ Model trained successfully!")
        print(f"📊 Dataset loaded: {self.df.shape}")
        print(f"🔧 Features: {len(self.feature_columns)}")
        print(f"🎯 Targets: {len(self.target_columns)}")
    
    def get_user_input(self):
        """Get input from user for soil and weather parameters"""
        print("\n" + "="*60)
        print("🥔 NYAMAGABE IRISH POTATO FARMING DASHBOARD")
        print("🌱 Climate-Smart Agriculture Decision Support System")
        print("="*60)
        
        print("\n📋 Please enter your farm parameters:")
        print("-" * 40)
        
        # Soil parameters
        print("\n🌱 SOIL PARAMETERS:")
        soil_params = {}
        soil_params['nitrogen'] = float(input("Nitrogen (mg/kg) [default: 45]: ") or 45)
        soil_params['phosphorus'] = float(input("Phosphorus (mg/kg) [default: 25]: ") or 25)
        soil_params['potassium'] = float(input("Potassium (mg/kg) [default: 180]: ") or 180)
        soil_params['ph'] = float(input("Soil pH [default: 5.8]: ") or 5.8)
        soil_params['organic_carbon'] = float(input("Organic Carbon (%) [default: 2.5]: ") or 2.5)
        soil_params['soil_moisture'] = float(input("Soil Moisture (%) [default: 25]: ") or 25)
        
        # Weather parameters
        print("\n🌤️ WEATHER PARAMETERS:")
        weather_params = {}
        weather_params['rainfall'] = float(input("Rainfall (mm/season) [default: 850]: ") or 850)
        weather_params['temperature_avg'] = float(input("Avg Temperature (°C) [default: 16.5]: ") or 16.5)
        weather_params['humidity'] = float(input("Humidity (%) [default: 75]: ") or 75)
        weather_params['solar_radiation'] = float(input("Solar Radiation (MJ/m²/day) [default: 18.5]: ") or 18.5)
        
        return soil_params, weather_params
    
    def make_predictions(self, soil_params, weather_params):
        """Make predictions based on input values"""
        
        # Collect all input values
        input_data = {}
        input_data.update(soil_params)
        input_data.update(weather_params)
        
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
    
    def display_results(self, predictions, input_data):
        """Display prediction results with analysis"""
        
        yield_pred, co2_pred, n2o_pred, ch4_pred, ghg_pred = predictions
        
        print("\n📊 PREDICTION RESULTS")
        print("="*50)
        
        # Create results table
        results_data = [
            ["Yield", f"{yield_pred:.0f} kg/ha", self._get_yield_status(yield_pred)],
            ["CO₂ Emissions", f"{co2_pred:.0f} kg/ha", self._get_co2_status(co2_pred)],
            ["N₂O Emissions", f"{n2o_pred:.2f} kg/ha", self._get_n2o_status(n2o_pred)],
            ["CH₄ Emissions", f"{ch4_pred:.2f} kg/ha", self._get_ch4_status(ch4_pred)],
            ["GHG Equivalent", f"{ghg_pred:.0f} kg CO₂-eq/ha", self._get_ghg_status(ghg_pred)]
        ]
        
        print(f"{'Parameter':<15} {'Predicted Value':<20} {'Status':<15}")
        print("-" * 50)
        for row in results_data:
            print(f"{row[0]:<15} {row[1]:<20} {row[2]:<15}")
        
        # Performance indicators
        print("\n🎯 PERFORMANCE INDICATORS")
        print("="*30)
        
        # Calculate efficiency metrics
        yield_efficiency = yield_pred / ghg_pred * 1000  # kg yield per ton CO2-eq
        
        print(f"📈 Yield Efficiency: {yield_efficiency:.2f} kg yield per ton CO₂-eq")
        
        if yield_efficiency > 2.5:
            print("✅ Excellent: High yield with low emissions")
        elif yield_efficiency > 2.0:
            print("🟡 Good: Balanced yield and emissions")
        else:
            print("🔴 Needs Improvement: High emissions relative to yield")
        
        # Recommendations
        print("\n💡 FARMER RECOMMENDATIONS")
        print("="*35)
        
        recommendations = self._generate_recommendations(input_data, predictions)
        
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec}")
        
        return results_data
    
    def _get_yield_status(self, yield_pred):
        """Get yield status based on prediction"""
        if yield_pred > 20000:
            return "Good"
        elif yield_pred > 15000:
            return "Average"
        else:
            return "Low"
    
    def _get_co2_status(self, co2_pred):
        """Get CO2 status based on prediction"""
        if co2_pred < 8000:
            return "Moderate"
        else:
            return "High"
    
    def _get_n2o_status(self, n2o_pred):
        """Get N2O status based on prediction"""
        if n2o_pred < 6:
            return "Low"
        elif n2o_pred < 8:
            return "Moderate"
        else:
            return "High"
    
    def _get_ch4_status(self, ch4_pred):
        """Get CH4 status based on prediction"""
        if ch4_pred < 1.0:
            return "Low"
        else:
            return "Moderate"
    
    def _get_ghg_status(self, ghg_pred):
        """Get GHG status based on prediction"""
        if ghg_pred < 10000:
            return "Moderate"
        else:
            return "High"
    
    def _generate_recommendations(self, input_data, predictions):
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
    
    def show_performance_plots(self):
        """Display model performance and data insights"""
        print("\n📊 Generating performance visualizations...")
        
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
        plt.savefig('dashboard_performance_plots.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Performance plots saved as 'dashboard_performance_plots.png'")
    
    def export_results(self, predictions, input_data):
        """Export results to CSV file"""
        yield_pred, co2_pred, n2o_pred, ch4_pred, ghg_pred = predictions
        
        # Create export dataframe
        export_data = {
            'Parameter': list(input_data.keys()),
            'Value': list(input_data.values()),
            'Unit': ['mg/kg', 'mg/kg', 'mg/kg', '', '%', '%', 'mm/season', '°C', '%', 'MJ/m²/day'] + 
                    ['mg/kg', 'mg/kg', '%', 'g/cm³', '%', '%', '°C', '°C', 'm/s', 'mm/season']
        }
        
        export_df = pd.DataFrame(export_data)
        
        # Add predictions
        predictions_data = {
            'Parameter': ['Yield', 'CO₂ Emissions', 'N₂O Emissions', 'CH₄ Emissions', 'GHG Equivalent'],
            'Predicted Value': predictions,
            'Unit': ['kg/ha', 'kg/ha', 'kg/ha', 'kg/ha', 'kg CO₂-eq/ha']
        }
        
        predictions_df = pd.DataFrame(predictions_data)
        
        # Save to CSV
        with open('potato_farming_results.csv', 'w') as f:
            f.write("# Nyamagabe Irish Potato Farming Results\n")
            f.write(f"# Generated on: {pd.Timestamp.now()}\n\n")
            f.write("## INPUT PARAMETERS\n")
            export_df.to_csv(f, index=False)
            f.write("\n\n## PREDICTIONS\n")
            predictions_df.to_csv(f, index=False)
        
        print("✅ Results exported to 'potato_farming_results.csv'")
    
    def run_interactive_session(self):
        """Run the interactive dashboard session"""
        while True:
            try:
                # Get user input
                soil_params, weather_params = self.get_user_input()
                
                # Make predictions
                predictions, input_data = self.make_predictions(soil_params, weather_params)
                
                # Display results
                self.display_results(predictions, input_data)
                
                # Ask for next action
                print("\n" + "="*60)
                print("What would you like to do next?")
                print("1. Make another prediction")
                print("2. Show performance plots")
                print("3. Export current results")
                print("4. Exit")
                
                choice = input("\nEnter your choice (1-4): ").strip()
                
                if choice == '1':
                    continue
                elif choice == '2':
                    self.show_performance_plots()
                elif choice == '3':
                    self.export_results(predictions, input_data)
                elif choice == '4':
                    print("\n👋 Thank you for using the Nyamagabe Potato Farming Dashboard!")
                    print("🌱 Happy farming and stay climate-smart!")
                    break
                else:
                    print("❌ Invalid choice. Please try again.")
                
            except KeyboardInterrupt:
                print("\n\n👋 Dashboard session interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ An error occurred: {e}")
                print("Please try again with valid inputs.")

def main():
    """Main function to run the dashboard"""
    print("🥔 Starting Nyamagabe Irish Potato Farming Dashboard...")
    print("🌱 Climate-Smart Agriculture Decision Support System")
    
    # Initialize dashboard
    dashboard = PotatoFarmingDashboard()
    
    # Run interactive session
    dashboard.run_interactive_session()

if __name__ == "__main__":
    main()
