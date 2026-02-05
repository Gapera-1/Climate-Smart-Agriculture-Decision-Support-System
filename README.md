# 🥔 Nyamagabe Irish Potato Farming Dashboard

## 🌱 Climate-Smart Agriculture Decision Support System

A comprehensive machine learning framework for optimizing potato production while minimizing greenhouse gas emissions in Nyamagabe district, Rwanda.

## 📋 Project Overview

This project provides farmers and researchers with data-driven tools to:
- Predict potato yield based on soil and weather parameters
- Estimate greenhouse gas emissions (CO₂, N₂O, CH₄)
- Optimize farming practices for climate-smart agriculture
- Make informed decisions for sustainable potato production

## 🎯 Key Features

- **Interactive Web Dashboard**: Real-time predictions with adjustable parameters
- **Machine Learning Models**: Combined multi-output regression for yield and emissions
- **Advanced Visualizations**: Publication-quality charts and graphs
- **Personalized Recommendations**: Actionable insights for farmers
- **Export Functionality**: Download results for record-keeping

## 📁 Project Structure

```
Part1/
├── README.md                          # This file
├── dataset_preparation.py             # Step 1: Data generation and preprocessing
├── preanalysis_exploration.py         # Step 2: Feature analysis and statistical testing
├── correlation_analysis.py             # Step 3: Correlation matrix and analysis
├── machine_learning_modeling.py       # Step 4: ML model training and evaluation
├── advanced_visualization.py          # Step 5: Publication-quality visualizations
├── dashboard_standalone.py            # Terminal-based interactive dashboard
├── dashboard_web.py                   # Web-based dashboard (Streamlit)
├── colab_dashboard.ipynb              # Google Colab notebook version
├── research_article.md                # 8,000-word journal article
├── nyamagabe_potato_dataset_*.csv     # Generated datasets
└── *.png/*.pdf                        # Generated visualizations
```

## 🚀 Quick Start

### Option 1: Web Dashboard (Recommended)

1. **Install dependencies:**
```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn
```

2. **Run the web dashboard:**
```bash
streamlit run dashboard_web.py
```

3. **Open your browser** and go to `http://localhost:8501`

### Option 2: Terminal Dashboard

1. **Run the standalone version:**
```bash
python dashboard_standalone.py
```

2. **Follow the interactive prompts** to input your farm parameters

### Option 3: Google Colab

1. **Upload** `colab_dashboard.ipynb` to Google Colab
2. **Run cells sequentially** to use the interactive dashboard

## 📊 Input Parameters

### 🌱 Soil Parameters
- **Nitrogen** (mg/kg): 10-100
- **Phosphorus** (mg/kg): 5-60
- **Potassium** (mg/kg): 50-400
- **Soil pH**: 4.0-8.0
- **Organic Carbon** (%): 0.5-5.0
- **Soil Moisture** (%): 5-50

### 🌤️ Weather Parameters
- **Rainfall** (mm/season): 400-1500
- **Average Temperature** (°C): 10-25
- **Humidity** (%): 40-95
- **Solar Radiation** (MJ/m²/day): 10-30

## 📈 Output Predictions

- **Yield** (kg/ha): Potato production estimate
- **CO₂ Emissions** (kg/ha): Carbon dioxide from soil and management
- **N₂O Emissions** (kg/ha): Nitrous oxide from nitrogen fertilization
- **CH₄ Emissions** (kg/ha): Methane from anaerobic conditions
- **GHG Equivalent** (kg CO₂-eq/ha): Total greenhouse gas impact

## 🎯 Performance Metrics

- **Model R²**: 0.616 (combined multi-output model)
- **Training Dataset**: 1,000 samples
- **Features**: 24 soil and weather parameters
- **Targets**: 5 output variables

## 💡 Farmer Recommendations

The dashboard provides personalized recommendations based on:

- **Nitrogen Management**: Optimize fertilizer application
- **Soil Health**: Improve organic matter and pH
- **Water Management**: Irrigation and drainage suggestions
- **Emission Reduction**: Strategies to minimize environmental impact
- **Yield Optimization**: Practices to maximize productivity

## 📚 Research Background

### Study Area
- **Location**: Nyamagabe district, Southern Province, Rwanda
- **Altitude**: 1,800-2,500 meters above sea level
- **Climate**: Cool highland conditions, ideal for potatoes
- **Soil Types**: Andisols and Nitisols (volcanic origin)

### Key Findings
- **Nitrogen** is the strongest predictor for both yield and N₂O emissions
- **Organic carbon** significantly influences CO₂ emissions
- **Temperature** affects all emission types
- **Balanced fertilization** improves yield efficiency

## 🛠️ Technical Details

### Machine Learning Models
- **Primary Model**: Ridge Regression (α=1.0)
- **Alternative Models**: Linear, Lasso, Random Forest, Gradient Boosting, SVR
- **Validation**: 5-fold cross-validation
- **Evaluation Metrics**: R², RMSE, MAE

### Data Processing
- **Feature Scaling**: StandardScaler normalization
- **Outlier Removal**: IQR method (except for yield variation)
- **Correlation Analysis**: Pearson correlation coefficients
- **Feature Importance**: Multiple methods (correlation, mutual information, Random Forest)

## 📄 Publications

- **Research Article**: 8,000-word journal-ready manuscript (`research_article.md`)
- **APA 7th Edition**: Properly formatted with verified DOIs
- **Sections**: Abstract, Introduction, Literature Review, Methods, Results, Discussion, Conclusion

## 🌍 Impact and Applications

### For Farmers
- **Decision Support**: Real-time predictions for planning
- **Resource Optimization**: Efficient use of fertilizers and water
- **Risk Management**: Understanding yield-emission trade-offs
- **Record Keeping**: Export functionality for documentation

### For Researchers
- **Data Analysis**: Comprehensive correlation and feature analysis
- **Model Development**: Multi-output regression framework
- **Visualization Tools**: Publication-quality charts and graphs
- **Methodology**: Reproducible analysis pipeline

### For Policy Makers
- **Climate Goals**: Support for emission reduction targets
- **Agricultural Planning**: Data-driven policy development
- **Extension Services**: Tools for farmer education
- **Monitoring Systems**: Framework for impact assessment

## 🔧 Installation and Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Required Packages
```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit ipywidgets
```

### Development Setup
```bash
git clone <repository-url>
cd Part1
pip install -r requirements.txt
```

## 📱 Usage Examples

### Web Dashboard Usage
1. Open `http://localhost:8501` in your browser
2. Adjust soil and weather parameters using sliders
3. Click "Make Predictions" to see results
4. Review recommendations and performance indicators
5. Export results as CSV for documentation

### Terminal Dashboard Usage
```bash
python dashboard_standalone.py
```
Follow the interactive prompts to input parameters and receive predictions.

## 🤝 Contributing

This project is part of climate-smart agriculture research in Rwanda. For contributions:

1. **Data Validation**: Field testing and model improvement
2. **Feature Enhancement**: Additional parameters and crops
3. **User Interface**: Improvements to dashboard usability
4. **Documentation**: Translation and localization

## 📞 Contact and Support

- **Research Team**: Department of Agricultural Sciences, University of Rwanda
- **Technical Support**: For dashboard issues and feature requests
- **Field Support**: For implementation and training

## 📄 License

This project is part of agricultural research and development initiatives in Rwanda. Usage is encouraged for educational and research purposes.

## 🙏 Acknowledgments

- **Ministry of Agriculture (MINAGRI)**: Rwanda agricultural data and support
- **Rwanda Development Board (RDB)**: Economic development initiatives
- **University of Rwanda**: Research infrastructure and expertise
- **Farmers in Nyamagabe**: Field insights and validation

## 🔄 Version History

- **v1.0**: Initial release with complete analysis pipeline
- **v1.1**: Web dashboard implementation
- **v1.2**: Enhanced visualizations and export functionality
- **v1.3**: Performance optimizations and bug fixes

## 🌟 Future Developments

- **Mobile App**: Native Android/iOS application
- **Multi-Crop Support**: Extension to other Rwandan crops
- **Climate Scenarios**: Future climate impact projections
- **Economic Analysis**: Cost-benefit optimization
- **Sensor Integration**: Real-time field data collection

---

**🥔 Supporting Climate-Smart Agriculture in Rwanda**

*This dashboard helps farmers optimize potato production while protecting the environment for future generations.*
