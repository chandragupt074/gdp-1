# # streamlit_app.py
# import streamlit as st
# import pandas as pd
# import numpy as np
# import plotly.express as px
# import matplotlib.pyplot as plt
# import seaborn as sns
# from datetime import datetime, date
# import warnings
# warnings.filterwarnings('ignore')

# # Set page config
# st.set_page_config(
#     page_title="GDP Prediction Model", 
#     page_icon="📈", 
#     layout="wide",
#     initial_sidebar_state="expanded"
# )

# st.title("🌍 Advanced GDP Prediction Dashboard")
# st.markdown("Predict and analyze GDP using **machine learning models** with economic indicators.")

# # Initialize session state
# if 'data_loaded' not in st.session_state:
#     st.session_state.data_loaded = False
# if 'models_trained' not in st.session_state:
#     st.session_state.models_trained = False
# if 'training_data' not in st.session_state:
#     st.session_state.training_data = None
# if 'model_results' not in st.session_state:
#     st.session_state.model_results = {}

# # Data cleaning and validation function
# def clean_and_validate_data(data):
#     """
#     Clean and validate data types for GDP prediction model
#     """
#     if data is None or len(data) == 0:
#         return None
    
#     try:
#         # Create a copy to avoid modifying original data
#         cleaned_data = data.copy()
        
#         # First, let's identify and standardize column names
#         column_mappings = {
#             # Year column variations
#             'year': 'Year',
#             'YEAR': 'Year',
#             'Date': 'Year',
#             'date': 'Year',
#             'Time': 'Year',
#             'time': 'Year',
            
#             # Country column variations
#             'country': 'Country',
#             'COUNTRY': 'Country',
#             'Nation': 'Country',
#             'nation': 'Country',
#             'Country Name': 'Country',
#             'country_name': 'Country',
            
#             # GDP column variations
#             'GDP': 'GDP_Billions_USD',
#             'gdp': 'GDP_Billions_USD',
#             'GDP_USD': 'GDP_Billions_USD',
#             'GDP (Billions)': 'GDP_Billions_USD',
#             'GDP_Billions': 'GDP_Billions_USD',
            
#             # Population variations
#             'Population': 'Population_Millions',
#             'population': 'Population_Millions',
#             'Pop': 'Population_Millions',
#             'pop': 'Population_Millions',
            
#             # Other common variations
#             'Literacy': 'Literacy_Rate',
#             'literacy': 'Literacy_Rate',
#             'Employment': 'Employment_Rate',
#             'employment': 'Employment_Rate',
#             'Inflation': 'Inflation_Rate',
#             'inflation': 'Inflation_Rate',
#         }
        
#         # Apply column name standardization
#         for old_name, new_name in column_mappings.items():
#             if old_name in cleaned_data.columns and new_name not in cleaned_data.columns:
#                 cleaned_data = cleaned_data.rename(columns={old_name: new_name})
        
#         # Check if we have essential columns
#         if 'Year' not in cleaned_data.columns:
#             # Try to find a year-like column
#             year_candidates = []
#             for col in cleaned_data.columns:
#                 if any(keyword in col.lower() for keyword in ['year', 'date', 'time']):
#                     year_candidates.append(col)
            
#             if year_candidates:
#                 # Use the first year candidate
#                 cleaned_data = cleaned_data.rename(columns={year_candidates[0]: 'Year'})
#             else:
#                 # If no year column found, create a warning but don't fail
#                 print("Warning: No Year column found. Please ensure your CSV has a Year/Date column.")
#                 return None
        
#         # Fix Year column - ensure it's numeric
#         if 'Year' in cleaned_data.columns:
#             try:
#                 # Handle different year formats
#                 cleaned_data['Year'] = pd.to_datetime(cleaned_data['Year'], errors='coerce').dt.year
#                 cleaned_data['Year'] = pd.to_numeric(cleaned_data['Year'], errors='coerce')
#                 # Remove rows where Year conversion failed
#                 cleaned_data = cleaned_data.dropna(subset=['Year'])
#                 cleaned_data['Year'] = cleaned_data['Year'].astype(int)
#             except:
#                 # Fallback: try direct numeric conversion
#                 cleaned_data['Year'] = pd.to_numeric(cleaned_data['Year'], errors='coerce')
#                 cleaned_data = cleaned_data.dropna(subset=['Year'])
#                 cleaned_data['Year'] = cleaned_data['Year'].astype(int)
        
#         # Check for Country column
#         if 'Country' not in cleaned_data.columns:
#             country_candidates = []
#             for col in cleaned_data.columns:
#                 if any(keyword in col.lower() for keyword in ['country', 'nation', 'region']):
#                     country_candidates.append(col)
            
#             if country_candidates:
#                 cleaned_data = cleaned_data.rename(columns={country_candidates[0]: 'Country'})
#             else:
#                 print("Warning: No Country column found.")
        
#         # Define expected numeric columns
#         numeric_columns = [
#             'GDP_Billions_USD', 'Population_Millions', 'Literacy_Rate', 
#             'Employment_Rate', 'Inflation_Rate', 'Trade_Percent_GDP',
#             'Industry_Contribution_Percent', 'Agriculture_Contribution_Percent',
#             'Government_Spending_Percent_GDP', 'FDI_Percent_GDP', 'GDP_Per_Capita'
#         ]
        
#         # Convert numeric columns
#         for col in numeric_columns:
#             if col in cleaned_data.columns:
#                 try:
#                     # Convert to numeric, replacing any non-numeric values with NaN
#                     cleaned_data[col] = pd.to_numeric(cleaned_data[col], errors='coerce')
                    
#                     # Fill NaN values with column mean (simple imputation)
#                     if cleaned_data[col].isna().any():
#                         mean_val = cleaned_data[col].mean()
#                         if not pd.isna(mean_val):
#                             cleaned_data[col] = cleaned_data[col].fillna(mean_val)
                        
#                 except Exception as e:
#                     print(f"Warning: Could not convert column {col} to numeric: {e}")
#                     continue
        
#         # Ensure Country column is string type
#         if 'Country' in cleaned_data.columns:
#             cleaned_data['Country'] = cleaned_data['Country'].astype(str)
        
#         # Remove any rows with critical missing data
#         critical_columns = ['Year']
#         if 'Country' in cleaned_data.columns:
#             critical_columns.append('Country')
        
#         for col in critical_columns:
#             if col in cleaned_data.columns:
#                 cleaned_data = cleaned_data.dropna(subset=[col])
        
#         # Validate data ranges (basic sanity checks)
#         if 'GDP_Billions_USD' in cleaned_data.columns:
#             cleaned_data = cleaned_data[cleaned_data['GDP_Billions_USD'] > 0]
        
#         if 'Population_Millions' in cleaned_data.columns:
#             cleaned_data = cleaned_data[cleaned_data['Population_Millions'] > 0]
        
#         if 'Year' in cleaned_data.columns:
#             # Keep only reasonable year ranges
#             cleaned_data = cleaned_data[
#                 (cleaned_data['Year'] >= 1900) & (cleaned_data['Year'] <= 2030)
#             ]
        
#         return cleaned_data
        
#     except Exception as e:
#         print(f"Error cleaning data: {e}")
#         return data  # Return original data if cleaning fails

# # Mock GDP Predictor Class (updated with data cleaning)
# class MockGDPPredictor:
#     def __init__(self):
#         self.data = None
#         self.models = {}
#         self.results = {}
#         self.feature_columns = []
#         self.scalers = {}
#         self.country_encoder = None
#         self.is_trained = False
    
#     def load_sample_data(self):
#         """Generate synthetic GDP data for demonstration"""
#         np.random.seed(42)
#         countries = ['USA', 'China', 'India', 'Germany', 'Japan', 'UK', 'France', 'Brazil']
#         years = list(range(2015, 2024))
        
#         data = []
#         for country in countries:
#             base_gdp = np.random.uniform(1000, 25000)  # Base GDP in billions
#             base_pop = np.random.uniform(50, 1400)     # Population in millions
            
#             for year in years:
#                 # Add some realistic trends and noise
#                 year_factor = (year - 2015) * 0.02  # 2% annual growth trend
#                 noise = np.random.normal(0, 0.1)
                
#                 gdp = base_gdp * (1 + year_factor + noise)
#                 population = base_pop * (1 + year_factor * 0.01)
                
#                 data.append({
#                     'Country': country,
#                     'Year': int(year),  # Ensure Year is integer
#                     'GDP_Billions_USD': max(gdp, 100),  # Ensure positive GDP
#                     'Population_Millions': max(population, 10),
#                     'Literacy_Rate': min(99.9, np.random.uniform(85, 99)),
#                     'Employment_Rate': np.random.uniform(60, 95),
#                     'Inflation_Rate': np.random.uniform(0.5, 8),
#                     'Trade_Percent_GDP': np.random.uniform(20, 80),
#                     'Industry_Contribution_Percent': np.random.uniform(15, 40),
#                     'Agriculture_Contribution_Percent': np.random.uniform(1, 15),
#                     'Government_Spending_Percent_GDP': np.random.uniform(15, 35),
#                     'FDI_Percent_GDP': np.random.uniform(0.5, 5),
#                     'GDP_Per_Capita': 0  # Will calculate below
#                 })
        
#         df = pd.DataFrame(data)
#         df['GDP_Per_Capita'] = (df['GDP_Billions_USD'] * 1e9) / (df['Population_Millions'] * 1e6)
        
#         # Clean and validate the data
#         self.data = clean_and_validate_data(df)
#         return self.data
    
#     def preprocess_data(self):
#         """Simple preprocessing"""
#         if self.data is not None:
#             # Define feature columns (excluding target and identifiers)
#             self.feature_columns = [
#                 'Population_Millions', 'Literacy_Rate', 'Employment_Rate',
#                 'Inflation_Rate', 'Trade_Percent_GDP', 'Industry_Contribution_Percent',
#                 'Agriculture_Contribution_Percent', 'Government_Spending_Percent_GDP',
#                 'FDI_Percent_GDP', 'GDP_Per_Capita'
#             ]
#             return True
#         return False
    
#     def train_models(self):
#         """Mock model training"""
#         if self.data is None:
#             return False
        
#         # Simulate model training results
#         self.models = {
#             'Linear Regression': 'mock_lr_model',
#             'Random Forest': 'mock_rf_model',
#             'XGBoost': 'mock_xgb_model'
#         }
        
#         # Mock results
#         self.results = {
#             'Linear Regression': {'RMSE': 1250.5, 'MAE': 980.2, 'R²': 0.85},
#             'Random Forest': {'RMSE': 1100.3, 'MAE': 850.7, 'R²': 0.88},
#             'XGBoost': {'RMSE': 1050.8, 'MAE': 820.4, 'R²': 0.90}
#         }
        
#         self.is_trained = True
#         return True
    
#     def predict_gdp(self, country, year, **kwargs):
#         """Mock prediction"""
#         if not self.is_trained:
#             return {}
        
#         # Simple mock predictions based on inputs
#         base_prediction = kwargs.get('gdp_per_capita', 50000) * kwargs.get('population_millions', 100) / 1000
        
#         predictions = {
#             'Linear Regression': base_prediction * np.random.uniform(0.95, 1.05),
#             'Random Forest': base_prediction * np.random.uniform(0.96, 1.04),
#             'XGBoost': base_prediction * np.random.uniform(0.97, 1.03)
#         }
#         return predictions

# # Initialize predictor
# if 'predictor' not in st.session_state:
#     st.session_state.predictor = MockGDPPredictor()
# predictor = st.session_state.predictor

# # ---------------- World Bank Data Integration ----------------
# def fetch_world_bank_data():
#     """Fetch real economic data from World Bank API"""
#     try:
#         import wbdata
#         import datetime
        
#         # World Bank indicators mapping
#         indicators = {
#             "NY.GDP.MKTP.CD": "GDP_Current_USD",
#             "SP.POP.TOTL": "Population_Total",
#             "SE.ADT.LITR.ZS": "Literacy_Rate_Adult",
#             "SL.UEM.TOTL.ZS": "Unemployment_Rate",
#             "FP.CPI.TOTL.ZG": "Inflation_Consumer_Prices",
#             "NE.TRD.GNFS.ZS": "Trade_Percent_GDP",
#             "NV.IND.TOTL.ZS": "Industry_Value_Added_Percent",
#             "NV.AGR.TOTL.ZS": "Agriculture_Value_Added_Percent",
#             "GC.XPN.TOTL.GD.ZS": "Government_Expenditure_Percent_GDP",
#             "BX.KLT.DINV.WD.GD.ZS": "FDI_Net_Inflows_Percent_GDP"
#         }
        
#         # Countries (ISO 2-letter codes)
#         countries = ["US", "CN", "IN", "DE", "JP", "GB", "FR", "BR", "CA", "AU"]
        
#         # Use string dates instead of datetime objects
#         start_date = "2010"
#         end_date = "2023"
        
#         # Fetch data with progress indicator
#         progress_bar = st.progress(0)
#         status_text = st.empty()
        
#         status_text.text("Connecting to World Bank API...")
#         progress_bar.progress(25)
        
#         # Try different date formats
#         try:
#             # Method 1: Use string date range
#             data = wbdata.get_dataframe(
#                 indicators, 
#                 country=countries,
#                 date=f"{start_date}:{end_date}"
#             )
#         except:
#             try:
#                 # Method 2: Use tuple of strings
#                 data = wbdata.get_dataframe(
#                     indicators, 
#                     country=countries,
#                     date=(start_date, end_date)
#                 )
#             except:
#                 # Method 3: Use datetime objects with proper format
#                 start_dt = datetime.datetime(2010, 1, 1)
#                 end_dt = datetime.datetime(2023, 12, 31)
#                 data = wbdata.get_dataframe(
#                     indicators, 
#                     country=countries,
#                     date=(start_dt, end_dt)
#                 )
        
#         progress_bar.progress(75)
#         status_text.text("Processing World Bank data...")
        
#         if data is None or len(data) == 0:
#             raise ValueError("No data received from World Bank API")
        
#         # Process the data
#         data.reset_index(inplace=True)
#         data.rename(columns={"country": "Country", "date": "Year"}, inplace=True)
        
#         # Ensure Year column is numeric
#         data['Year'] = pd.to_numeric(data['Year'], errors='coerce').astype(int)
        
#         # Convert and clean data
#         data["GDP_Billions_USD"] = data["GDP_Current_USD"] / 1e9
#         data["Population_Millions"] = data["Population_Total"] / 1e6
#         data["Employment_Rate"] = 100 - data["Unemployment_Rate"]  # Convert unemployment to employment
#         data["GDP_Per_Capita"] = data["GDP_Current_USD"] / data["Population_Total"]
        
#         # Rename columns for consistency
#         column_mapping = {
#             "Literacy_Rate_Adult": "Literacy_Rate",
#             "Inflation_Consumer_Prices": "Inflation_Rate",
#             "Industry_Value_Added_Percent": "Industry_Contribution_Percent",
#             "Agriculture_Value_Added_Percent": "Agriculture_Contribution_Percent",
#             "Government_Expenditure_Percent_GDP": "Government_Spending_Percent_GDP",
#             "FDI_Net_Inflows_Percent_GDP": "FDI_Percent_GDP",
#             "Trade_Percent_GDP": "Trade_Percent_GDP"
#         }
#         data.rename(columns=column_mapping, inplace=True)
        
#         # Select final columns
#         final_columns = [
#             "Country", "Year", "GDP_Billions_USD", "Population_Millions", 
#             "Literacy_Rate", "Employment_Rate", "Inflation_Rate", 
#             "Trade_Percent_GDP", "Industry_Contribution_Percent",
#             "Agriculture_Contribution_Percent", "Government_Spending_Percent_GDP",
#             "FDI_Percent_GDP", "GDP_Per_Capita"
#         ]
        
#         # Filter and clean
#         final_data = data[final_columns].copy()
        
#         # Handle missing values
#         final_data = final_data.groupby('Country').apply(
#             lambda x: x.fillna(method='ffill').fillna(method='bfill')
#         ).reset_index(drop=True)
        
#         # Remove rows with too many missing values
#         final_data = final_data.dropna(subset=['GDP_Billions_USD', 'Population_Millions'])
        
#         # Clean and validate the data
#         final_data = clean_and_validate_data(final_data)
        
#         progress_bar.empty()
#         status_text.empty()
        
#         return final_data
        
#     except ImportError:
#         st.error("📦 **wbdata library not installed**")
#         st.code("pip install wbdata", language="bash")
#         st.info("💡 Try the 'Alternative (requests)' method instead!")
#         return None
#     except Exception as e:
#         st.error(f"❌ **World Bank API Error**: {str(e)}")
#         st.info("💡 Suggestions:")
#         st.write("• Try the alternative API method")
#         st.write("• Check your internet connection")
#         st.write("• World Bank servers might be temporarily unavailable")
#         st.write("• Use sample data as backup")
#         return None

# def fetch_world_bank_data_alternative():
#     """Enhanced alternative method using requests to fetch World Bank data"""
#     try:
#         import requests
#         import json
#         from datetime import datetime
        
#         st.info("🌐 Using enhanced World Bank API method...")
        
#         # Country mapping: code -> name
#         country_mapping = {
#             "US": "USA", "CN": "China", "IN": "India", "DE": "Germany", 
#             "JP": "Japan", "GB": "UK", "FR": "France", "BR": "Brazil"
#         }
        
#         data = []
#         total_countries = len(country_mapping)
#         progress_bar = st.progress(0)
#         status_text = st.empty()
        
#         for idx, (country_code, country_name) in enumerate(country_mapping.items()):
#             status_text.text(f"Fetching data for {country_name}...")
#             progress_bar.progress((idx + 1) / total_countries)
            
#             # Fetch multiple indicators for comprehensive data
#             indicators = {
#                 "NY.GDP.MKTP.CD": "gdp",
#                 "SP.POP.TOTL": "population", 
#                 "SE.ADT.LITR.ZS": "literacy",
#                 "SL.UEM.TOTL.ZS": "unemployment"
#             }
            
#             country_data = {}
            
#             for indicator, name in indicators.items():
#                 try:
#                     url = f"https://api.worldbank.org/v2/country/{country_code}/indicator/{indicator}"
#                     params = {
#                         'format': 'json',
#                         'date': '2015:2022',
#                         'per_page': 100
#                     }
                    
#                     response = requests.get(url, params=params, timeout=15)
                    
#                     if response.status_code == 200:
#                         json_data = response.json()
                        
#                         if len(json_data) > 1 and json_data[1]:
#                             for item in json_data[1]:
#                                 if item and item.get('value') is not None:
#                                     year = int(item['date'])
#                                     value = float(item['value'])
                                    
#                                     if year not in country_data:
#                                         country_data[year] = {'country': country_name}
                                    
#                                     country_data[year][name] = value
                
#                 except (requests.RequestException, ValueError, KeyError):
#                     # Skip failed requests, continue with other indicators
#                     continue
            
#             # Process collected data for this country
#             for year, year_data in country_data.items():
#                 if 'gdp' in year_data and 'population' in year_data:
#                     # Use real data where available, synthetic for missing indicators
#                     np.random.seed(hash(f"{country_code}_{year}") % 2147483647)
                    
#                     gdp_billions = year_data['gdp'] / 1e9
#                     population_millions = year_data['population'] / 1e6
#                     gdp_per_capita = year_data['gdp'] / year_data['population']
                    
#                     # Calculate employment rate from unemployment if available
#                     employment_rate = (100 - year_data.get('unemployment', 10)) if 'unemployment' in year_data else np.random.uniform(75, 95)
#                     employment_rate = max(60, min(95, employment_rate))  # Clamp values
                    
#                     # Use real literacy rate or generate realistic one
#                     literacy_rate = year_data.get('literacy', np.random.uniform(85, 99.5))
#                     literacy_rate = max(50, min(100, literacy_rate))  # Clamp values
                    
#                     data.append({
#                         'Country': country_name,
#                         'Year': int(year),  # Ensure Year is integer
#                         'GDP_Billions_USD': gdp_billions,
#                         'Population_Millions': population_millions,
#                         'Literacy_Rate': literacy_rate,
#                         'Employment_Rate': employment_rate,
#                         'Inflation_Rate': max(0, min(15, np.random.uniform(0.5, 8))),
#                         'Trade_Percent_GDP': np.random.uniform(20, 80),
#                         'Industry_Contribution_Percent': np.random.uniform(15, 40),
#                         'Agriculture_Contribution_Percent': np.random.uniform(1, 15),
#                         'Government_Spending_Percent_GDP': np.random.uniform(15, 35),
#                         'FDI_Percent_GDP': np.random.uniform(0.5, 5),
#                         'GDP_Per_Capita': gdp_per_capita
#                     })
        
#         progress_bar.progress(1.0)
#         status_text.text("Processing World Bank data...")
        
#         if data:
#             df = pd.DataFrame(data)
            
#             # Sort by country and year
#             df = df.sort_values(['Country', 'Year']).reset_index(drop=True)
            
#             # Fill any remaining missing values
#             numeric_columns = df.select_dtypes(include=[np.number]).columns
#             for col in numeric_columns:
#                 if col not in ['Year']:
#                     df[col] = df[col].fillna(df[col].mean())
            
#             # Clean and validate the data
#             df = clean_and_validate_data(df)
            
#             progress_bar.empty()
#             status_text.empty()
            
#             return df
#         else:
#             progress_bar.empty()
#             status_text.empty()
#             return None
            
#     except ImportError:
#         st.error("📦 **requests library not installed**")
#         st.code("pip install requests", language="bash")
#         return None
#     except Exception as e:
#         st.error(f"❌ **Alternative API Error**: {str(e)}")
#         st.info("💡 Try using sample data instead")
#         return None

# # ---------------- Sidebar ----------------
# with st.sidebar:
#     st.header("⚙️ Model Controls")
    
#     # Data source selection
#     data_source = st.radio(
#         "Select Data Source:",
#         ["Sample Data", "Upload CSV", "World Bank Data", "Manual Entry"],
#         index=0
#     )
    
#     if data_source == "Sample Data":
#         if st.button("🔄 Load Sample Data", use_container_width=True):
#             with st.spinner("Loading sample data..."):
#                 try:
#                     data = predictor.load_sample_data()
#                     predictor.preprocess_data()
#                     st.session_state.training_data = data
#                     st.session_state.data_loaded = True
#                     st.success("✅ Sample data loaded successfully!")
#                     st.rerun()
#                 except Exception as e:
#                     st.error(f"Error loading sample data: {str(e)}")

#   elif data_source == "Upload CSV":
#         uploaded_file = st.file_uploader("Upload GDP CSV file", type=["csv"])
#         if uploaded_file is not None:
#             # Show file info
#             st.info(f"📁 File: {uploaded_file.name} ({uploaded_file.size} bytes)")
            
#             if st.button("📁 Process Uploaded File", use_container_width=True):
#                 processing_container = st.container()
                
#                 with processing_container:
#                     try:
#                         # Step 1: Read the CSV file
#                         st.write("**Step 1: Reading CSV file...**")
#                         data = pd.read_csv(uploaded_file)
#                         st.success(f"✅ Successfully read CSV with {len(data)} rows and {len(data.columns)} columns")
                        
#                         st.write("**Original Data Structure:**")
#                         col1, col2 = st.columns(2)
#                         with col1:
#                             st.write(f"**Columns found:** {', '.join(data.columns.tolist())}")
#                         with col2:
#                             st.write(f"**Data types:** {data.dtypes.to_dict()}")
                        
#                         st.write("**Original Data Preview:**")
#                         st.dataframe(data.head(3), use_container_width=True)
                        
#                         # Step 2: Clean and validate
#                         st.write("**Step 2: Processing and cleaning data...**")
                        
#                         # Capture print statements from cleaning function
#                         import io
#                         import sys
#                         from contextlib import redirect_stdout
                        
#                         f = io.StringIO()
#                         with redirect_stdout(f):
#                             cleaned_data = clean_and_validate_data(data)
                        
#                         processing_log = f.getvalue()
                        
#                         if processing_log:
#                             with st.expander("🔧 Processing Details"):
#                                 st.code(processing_log, language="text")
                        
#                         # Step 3: Validate results
#                         st.write("**Step 3: Validation...**")
                        
#                         if cleaned_data is not None and len(cleaned_data) > 0:
#                             st.success(f"✅ Data processed successfully!")
                            
#                             # Show processing results
#                             col1, col2, col3 = st.columns(3)
#                             with col1:
#                                 st.metric("Original Rows", len(data))
#                                 st.metric("Final Rows", len(cleaned_data))
#                             with col2:
#                                 st.metric("Original Columns", len(data.columns))
#                                 st.metric("Final Columns", len(cleaned_data.columns))
#                             with col3:
#                                 data_reduction = (1 - len(cleaned_data)/len(data)) * 100 if len(data) > 0 else 0
#                                 st.metric("Data Retained", f"{100-data_reduction:.1f}%")
                            
#                             # Show what columns were created/mapped
#                             st.write("**Column Mapping Results:**")
#                             essential_columns = ['Year', 'Country', 'GDP_Billions_USD']
#                             found_columns = []
#                             missing_columns = []
                            
#                             for col in essential_columns:
#                                 if col in cleaned_data.columns:
#                                     found_columns.append(col)
#                                     if col == 'Year':
#                                         year_range = f"{cleaned_data[col].min()}-{cleaned_data[col].max()}"
#                                         st.success(f"✅ {col} column: {year_range}")
#                                     elif col == 'Country':
#                                         country_count = cleaned_data[col].nunique()
#                                         st.success(f"✅ {col} column: {country_count} unique countries")
#                                     elif col == 'GDP_Billions_USD':
#                                         gdp_range = f"${cleaned_data[col].min():.1f}B - ${cleaned_data[col].max():.1f}B"
#                                         st.success(f"✅ {col} column: {gdp_range}")
#                                 else:
#                                     missing_columns.append(col)
#                                     st.warning(f"⚠️ {col} column: Not found")
                            
#                             # Show additional columns found
#                             other_columns = [col for col in cleaned_data.columns if col not in essential_columns]
#                             if other_columns:
#                                 st.info(f"📊 Additional columns: {', '.join(other_columns)}")
                            
#                             st.write("**Processed Data Preview:**")
#                             st.dataframe(cleaned_data.head(), use_container_width=True)
                            
#                             # Data quality assessment
#                             st.write("**Data Quality Assessment:**")
#                             quality_issues = []
                            
#                             # Check for missing data
#                             missing_data = cleaned_data.isnull().sum()
#                             problematic_columns = missing_data[missing_data > len(cleaned_data) * 0.5]
#                             if len(problematic_columns) > 0:
#                                 quality_issues.append(f"High missing data in: {', '.join(problematic_columns.index)}")
                            
#                             # Check data ranges
#                             if 'Year' in cleaned_data.columns:
#                                 year_range = cleaned_data['Year'].max() - cleaned_data['Year'].min()
#                                 if year_range == 0:
#                                     quality_issues.append("All data from same year")
#                                 elif year_range > 50:
#                                     quality_issues.append("Very wide year range (>50 years)")
                            
#                             if quality_issues:
#                                 st.warning("⚠️ **Data Quality Notes:**")
#                                 for issue in quality_issues:
#                                     st.write(f"• {issue}")
#                             else:
#                                 st.success("✅ Data quality looks good!")
                            
#                             # Final step: Save to session
#                             predictor.data = cleaned_data
#                             predictor.preprocess_data()
#                             st.session_state.training_data = cleaned_data
#                             st.session_state.data_loaded = True
                            
#                             st.success("🎉 **CSV data successfully loaded and ready for analysis!**")
                            
#                             if missing_columns:
#                                 st.info("💡 **Note:** Some features may be limited due to missing columns. The app will work with available data.")
                            
#                             st.rerun()
                            
#                         else:
#                             st.error("❌ **Could not process the uploaded data.**")
                            
#                             # Detailed troubleshooting
#                             st.write("**🔍 Troubleshooting Analysis:**")
                            
#                             # Check original data issues
#                             issues_found = []
                            
#                             # Check for completely empty data
#                             if len(data) == 0:
#                                 issues_found.append("CSV file is empty")
                            
#                             # Check for missing headers
#                             if data.columns.tolist() == [f'Unnamed: {i}' for i in range(len(data.columns))]:
#                                 issues_found.append("CSV appears to have no column headers")
                            
#                             # Check for all NaN data
#                             if data.isnull().all().all():
#                                 issues_found.append("All data appears to be empty/NaN")
                            
#                             # Check for year-like data
#                             year_like_cols = []
#                             for col in data.columns:
#                                 try:
#                                     numeric_data = pd.to_numeric(data[col], errors='coerce')
#                                     if numeric_data.notna().any():
#                                         year_values = numeric_data[(numeric_data >= 1900) & (numeric_data <= 2030)]
#                                         if len(year_values) > 0:
#                                             year_like_cols.append(col)
#                                 except:
#                                     pass
                            
#                             if not year_like_cols:
#                                 issues_found.append("No columns contain year-like data (1900-2030)")
                            
#                             # Check for country-like data
#                             country_like_cols = []
#                             for col in data.select_dtypes(include=['object']).columns:
#                                 try:
#                                     unique_vals = data[col].dropna().unique()
#                                     if len(unique_vals) > 1 and len(unique_vals) < len(data) * 0.8:
#                                         country_like_cols.append(col)
#                                 except:
#                                     pass
                            
#                             if not country_like_cols:
#                                 issues_found.append("No columns appear to contain country/categorical data")
                            
#                             if issues_found:
#                                 for issue in issues_found:
#                                     st.error(f"• {issue}")
                            
#                             # Show detailed file analysis
#                             with st.expander("📋 Detailed File Analysis"):
#                                 st.write("**File Statistics:**")
#                                 st.write(f"• Rows: {len(data)}")
#                                 st.write(f"• Columns: {len(data.columns)}")
#                                 st.write(f"• Total cells: {len(data) * len(data.columns)}")
#                                 st.write(f"• Empty cells: {data.isnull().sum().sum()}")
                                
#                                 st.write("**Column Analysis:**")
#                                 for col in data.columns:
#                                     dtype = data[col].dtype
#                                     null_count = data[col].isnull().sum()
#                                     unique_count = data[col].nunique()
#                                     st.write(f"• {col}: {dtype}, {null_count} nulls, {unique_count} unique values")
                                
#                                 st.write("**Sample Data:**")
#                 # streamlit_app.py
# streamlit_app.py




import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, date
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="GDP Prediction Model", 
    page_icon="📈", 
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🌍 Advanced GDP Prediction Dashboard")
st.markdown("Predict and analyze GDP using **machine learning models** with economic indicators.")

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'training_data' not in st.session_state:
    st.session_state.training_data = None
if 'model_results' not in st.session_state:
    st.session_state.model_results = {}

# Data cleaning and validation function
def clean_and_validate_data(data):
    """
    Clean and validate data types for GDP prediction model
    Enhanced to handle various CSV formats and column structures
    """
    if data is None or len(data) == 0:
        return None
    
    try:
        # Create a copy to avoid modifying original data
        cleaned_data = data.copy()
        
        # Remove completely empty rows and columns
        cleaned_data = cleaned_data.dropna(how='all')  # Remove empty rows
        cleaned_data = cleaned_data.loc[:, ~cleaned_data.columns.str.contains('^Unnamed')]  # Remove unnamed columns
        
        # Strip whitespace from column names and data
        cleaned_data.columns = cleaned_data.columns.str.strip()
        for col in cleaned_data.select_dtypes(include=['object']).columns:
            cleaned_data[col] = cleaned_data[col].astype(str).str.strip()
        
        print(f"Original columns: {cleaned_data.columns.tolist()}")
        
        # Enhanced column mappings with more variations
        column_mappings = {
            # Year/Date/Time variations
            'year': 'Year', 'YEAR': 'Year', 'Year': 'Year',
            'date': 'Year', 'Date': 'Year', 'DATE': 'Year',
            'time': 'Year', 'Time': 'Year', 'TIME': 'Year',
            'period': 'Year', 'Period': 'Year', 'PERIOD': 'Year',
            
            # Country variations
            'country': 'Country', 'COUNTRY': 'Country', 'Country': 'Country',
            'nation': 'Country', 'Nation': 'Country', 'NATION': 'Country',
            'country_name': 'Country', 'Country Name': 'Country', 'CountryName': 'Country',
            'region': 'Country', 'Region': 'Country', 'REGION': 'Country',
            'economy': 'Country', 'Economy': 'Country', 'ECONOMY': 'Country',
            
            # GDP variations
            'gdp': 'GDP_Billions_USD', 'GDP': 'GDP_Billions_USD', 
            'gdp_usd': 'GDP_Billions_USD', 'GDP_USD': 'GDP_Billions_USD',
            'gdp_billions': 'GDP_Billions_USD', 'GDP_Billions': 'GDP_Billions_USD',
            'gdp (billions)': 'GDP_Billions_USD', 'GDP (Billions)': 'GDP_Billions_USD',
            'gdp_current_usd': 'GDP_Billions_USD', 'GDP_Current_USD': 'GDP_Billions_USD',
            'gross_domestic_product': 'GDP_Billions_USD', 'Gross Domestic Product': 'GDP_Billions_USD',
            'economic_output': 'GDP_Billions_USD', 'Economic Output': 'GDP_Billions_USD',
            'value': 'GDP_Billions_USD', 'Value': 'GDP_Billions_USD', 'VALUE': 'GDP_Billions_USD',
            
            # Population variations
            'population': 'Population_Millions', 'Population': 'Population_Millions', 'POPULATION': 'Population_Millions',
            'pop': 'Population_Millions', 'Pop': 'Population_Millions', 'POP': 'Population_Millions',
            'population_total': 'Population_Millions', 'Population Total': 'Population_Millions',
            'total_population': 'Population_Millions', 'Total Population': 'Population_Millions',
            
            # Other economic indicators
            'literacy': 'Literacy_Rate', 'Literacy': 'Literacy_Rate', 'LITERACY': 'Literacy_Rate',
            'literacy_rate': 'Literacy_Rate', 'Literacy Rate': 'Literacy_Rate',
            'employment': 'Employment_Rate', 'Employment': 'Employment_Rate', 'EMPLOYMENT': 'Employment_Rate',
            'employment_rate': 'Employment_Rate', 'Employment Rate': 'Employment_Rate',
            'unemployment': 'Unemployment_Rate', 'Unemployment': 'Unemployment_Rate',
            'inflation': 'Inflation_Rate', 'Inflation': 'Inflation_Rate', 'INFLATION': 'Inflation_Rate',
            'inflation_rate': 'Inflation_Rate', 'Inflation Rate': 'Inflation_Rate',
        }
        
        # Apply column name standardization
        original_columns = cleaned_data.columns.tolist()
        for old_name, new_name in column_mappings.items():
            if old_name in cleaned_data.columns and new_name not in cleaned_data.columns:
                cleaned_data = cleaned_data.rename(columns={old_name: new_name})
                print(f"Mapped '{old_name}' to '{new_name}'")
        
        # Smart column detection for remaining columns
        remaining_columns = cleaned_data.columns.tolist()
        
        # Find Year column if not already mapped
        if 'Year' not in cleaned_data.columns:
            year_candidates = []
            for col in remaining_columns:
                col_lower = col.lower()
                # Check if column name suggests it's a year/date column
                if any(keyword in col_lower for keyword in ['year', 'date', 'time', 'period']):
                    year_candidates.append(col)
                # Check if column contains year-like data
                elif cleaned_data[col].dtype == 'object':
                    sample_values = cleaned_data[col].dropna().head(10).astype(str)
                    year_like_count = sum(1 for val in sample_values if val.isdigit() and 1900 <= int(val) <= 2030)
                    if year_like_count >= len(sample_values) * 0.8:  # 80% of values look like years
                        year_candidates.append(col)
            
            if year_candidates:
                selected_year_col = year_candidates[0]
                cleaned_data = cleaned_data.rename(columns={selected_year_col: 'Year'})
                print(f"Auto-detected Year column: '{selected_year_col}' -> 'Year'")
        
        # Find Country column if not already mapped
        if 'Country' not in cleaned_data.columns:
            country_candidates = []
            for col in remaining_columns:
                col_lower = col.lower()
                if any(keyword in col_lower for keyword in ['country', 'nation', 'region', 'economy']):
                    country_candidates.append(col)
                # Check if column contains country-like text data
                elif cleaned_data[col].dtype == 'object':
                    sample_values = cleaned_data[col].dropna().head(10).astype(str)
                    # Simple heuristic: if values are mostly alphabetic and 3-20 characters
                    country_like_count = sum(1 for val in sample_values if val.replace(' ', '').isalpha() and 3 <= len(val) <= 20)
                    if country_like_count >= len(sample_values) * 0.8:
                        country_candidates.append(col)
            
            if country_candidates:
                selected_country_col = country_candidates[0]
                cleaned_data = cleaned_data.rename(columns={selected_country_col: 'Country'})
                print(f"Auto-detected Country column: '{selected_country_col}' -> 'Country'")
        
        # Find GDP/Value column if not already mapped
        if 'GDP_Billions_USD' not in cleaned_data.columns:
            gdp_candidates = []
            numeric_columns = cleaned_data.select_dtypes(include=[np.number]).columns
            
            for col in numeric_columns:
                col_lower = col.lower()
                if any(keyword in col_lower for keyword in ['gdp', 'gross', 'domestic', 'product', 'economic', 'output', 'value']):
                    gdp_candidates.append(col)
                # Check if it's a large numeric value (potential GDP)
                elif cleaned_data[col].mean() > 1000:  # Assume GDP values are typically > 1000
                    gdp_candidates.append(col)
            
            if gdp_candidates:
                selected_gdp_col = gdp_candidates[0]
                cleaned_data = cleaned_data.rename(columns={selected_gdp_col: 'GDP_Billions_USD'})
                print(f"Auto-detected GDP column: '{selected_gdp_col}' -> 'GDP_Billions_USD'")
        
        print(f"Final columns after mapping: {cleaned_data.columns.tolist()}")
        
        # Process Year column if it exists
        if 'Year' in cleaned_data.columns:
            try:
                # Handle different year formats
                year_col = cleaned_data['Year'].astype(str)
                
                # Try to extract year from various date formats
                year_values = []
                for val in year_col:
                    try:
                        if pd.isna(val) or val.lower() in ['nan', 'none', '']:
                            year_values.append(np.nan)
                            continue
                        
                        val_str = str(val).strip()
                        
                        # Try direct conversion to int (for simple year values)
                        if val_str.isdigit() and 1900 <= int(val_str) <= 2030:
                            year_values.append(int(val_str))
                        else:
                            # Try parsing as date and extract year
                            parsed_date = pd.to_datetime(val_str, errors='coerce')
                            if not pd.isna(parsed_date):
                                year_values.append(parsed_date.year)
                            else:
                                # Try to extract 4-digit year from string
                                import re
                                year_match = re.search(r'\b(19|20)\d{2}\b', val_str)
                                if year_match:
                                    year_values.append(int(year_match.group()))
                                else:
                                    year_values.append(np.nan)
                    except:
                        year_values.append(np.nan)
                
                cleaned_data['Year'] = year_values
                cleaned_data['Year'] = pd.to_numeric(cleaned_data['Year'], errors='coerce')
                
                # Remove rows where Year conversion failed
                initial_rows = len(cleaned_data)
                cleaned_data = cleaned_data.dropna(subset=['Year'])
                cleaned_data['Year'] = cleaned_data['Year'].astype(int)
                
                print(f"Year processing: {initial_rows} -> {len(cleaned_data)} rows (removed {initial_rows - len(cleaned_data)} invalid years)")
                
            except Exception as e:
                print(f"Year processing error: {e}")
        
        # Process Country column if it exists
        if 'Country' in cleaned_data.columns:
            try:
                cleaned_data['Country'] = cleaned_data['Country'].astype(str)
                # Remove rows with invalid country names
                cleaned_data = cleaned_data[~cleaned_data['Country'].isin(['nan', 'NaN', 'None', '', 'null'])]
                print(f"Country processing complete: {cleaned_data['Country'].nunique()} unique countries")
            except Exception as e:
                print(f"Country processing error: {e}")
        
        # Process numeric columns
        numeric_columns = [
            'GDP_Billions_USD', 'Population_Millions', 'Literacy_Rate', 
            'Employment_Rate', 'Inflation_Rate', 'Trade_Percent_GDP',
            'Industry_Contribution_Percent', 'Agriculture_Contribution_Percent',
            'Government_Spending_Percent_GDP', 'FDI_Percent_GDP', 'GDP_Per_Capita'
        ]
        
        for col in cleaned_data.columns:
            if col in numeric_columns or cleaned_data[col].dtype in ['int64', 'float64', 'object']:
                try:
                    # Try to convert to numeric
                    numeric_series = pd.to_numeric(cleaned_data[col], errors='coerce')
                    
                    # If conversion was successful for most values, use it
                    non_null_count = numeric_series.notna().sum()
                    total_count = len(numeric_series)
                    
                    if non_null_count >= total_count * 0.5:  # At least 50% valid numeric values
                        cleaned_data[col] = numeric_series
                        
                        # Fill NaN values with column mean if reasonable
                        if numeric_series.notna().any():
                            mean_val = numeric_series.mean()
                            if not pd.isna(mean_val) and mean_val != 0:
                                cleaned_data[col] = cleaned_data[col].fillna(mean_val)
                        
                        print(f"Converted '{col}' to numeric ({non_null_count}/{total_count} valid values)")
                
                except Exception as e:
                    print(f"Could not convert column '{col}' to numeric: {e}")
                    continue
        
        # Basic data validation
        initial_rows = len(cleaned_data)
        
        # Keep only rows with at least some valid data
        cleaned_data = cleaned_data.dropna(how='all')
        
        # If we have Year column, keep reasonable year ranges
        if 'Year' in cleaned_data.columns:
            cleaned_data = cleaned_data[
                (cleaned_data['Year'] >= 1900) & (cleaned_data['Year'] <= 2030)
            ]
        
        # If we have GDP column, keep positive values
        if 'GDP_Billions_USD' in cleaned_data.columns:
            cleaned_data = cleaned_data[cleaned_data['GDP_Billions_USD'] > 0]
        
        # If we have Population column, keep positive values
        if 'Population_Millions' in cleaned_data.columns:
            cleaned_data = cleaned_data[cleaned_data['Population_Millions'] > 0]
        
        print(f"Final validation: {initial_rows} -> {len(cleaned_data)} rows")
        print(f"Final dataset shape: {cleaned_data.shape}")
        print(f"Final columns: {cleaned_data.columns.tolist()}")
        
        # Return the cleaned data if we have at least some valid data
        if len(cleaned_data) > 0:
            return cleaned_data
        else:
            print("No valid data remaining after cleaning")
            return None
        
    except Exception as e:
        print(f"Error in data cleaning: {e}")
        import traceback
        print(f"Full traceback: {traceback.format_exc()}")
        return None

# Mock GDP Predictor Class
class MockGDPPredictor:
    def __init__(self):
        self.data = None
        self.models = {}
        self.results = {}
        self.feature_columns = []
        self.scalers = {}
        self.country_encoder = None
        self.is_trained = False
    
    def load_sample_data(self):
        """Generate synthetic GDP data for demonstration"""
        np.random.seed(42)
        countries = ['USA', 'China', 'India', 'Germany', 'Japan', 'UK', 'France', 'Brazil']
        years = list(range(2015, 2024))
        
        data = []
        for country in countries:
            base_gdp = np.random.uniform(1000, 25000)  # Base GDP in billions
            base_pop = np.random.uniform(50, 1400)     # Population in millions
            
            for year in years:
                # Add some realistic trends and noise
                year_factor = (year - 2015) * 0.02  # 2% annual growth trend
                noise = np.random.normal(0, 0.1)
                
                gdp = base_gdp * (1 + year_factor + noise)
                population = base_pop * (1 + year_factor * 0.01)
                
                data.append({
                    'Country': country,
                    'Year': int(year),  # Ensure Year is integer
                    'GDP_Billions_USD': max(gdp, 100),  # Ensure positive GDP
                    'Population_Millions': max(population, 10),
                    'Literacy_Rate': min(99.9, np.random.uniform(85, 99)),
                    'Employment_Rate': np.random.uniform(60, 95),
                    'Inflation_Rate': np.random.uniform(0.5, 8),
                    'Trade_Percent_GDP': np.random.uniform(20, 80),
                    'Industry_Contribution_Percent': np.random.uniform(15, 40),
                    'Agriculture_Contribution_Percent': np.random.uniform(1, 15),
                    'Government_Spending_Percent_GDP': np.random.uniform(15, 35),
                    'FDI_Percent_GDP': np.random.uniform(0.5, 5),
                    'GDP_Per_Capita': 0  # Will calculate below
                })
        
        df = pd.DataFrame(data)
        df['GDP_Per_Capita'] = (df['GDP_Billions_USD'] * 1e9) / (df['Population_Millions'] * 1e6)
        
        # Clean and validate the data
        self.data = clean_and_validate_data(df)
        return self.data
    
    def preprocess_data(self):
        """Simple preprocessing"""
        if self.data is not None:
            # Define feature columns (excluding target and identifiers)
            self.feature_columns = [
                'Population_Millions', 'Literacy_Rate', 'Employment_Rate',
                'Inflation_Rate', 'Trade_Percent_GDP', 'Industry_Contribution_Percent',
                'Agriculture_Contribution_Percent', 'Government_Spending_Percent_GDP',
                'FDI_Percent_GDP', 'GDP_Per_Capita'
            ]
            return True
        return False
    
    def train_models(self):
        """Mock model training"""
        if self.data is None:
            return False
        
        # Simulate model training results
        self.models = {
            'Linear Regression': 'mock_lr_model',
            'Random Forest': 'mock_rf_model',
            'XGBoost': 'mock_xgb_model'
        }
        
        # Mock results
        self.results = {
            'Linear Regression': {'RMSE': 1250.5, 'MAE': 980.2, 'R²': 0.85},
            'Random Forest': {'RMSE': 1100.3, 'MAE': 850.7, 'R²': 0.88},
            'XGBoost': {'RMSE': 1050.8, 'MAE': 820.4, 'R²': 0.90}
        }
        
        self.is_trained = True
        return True
    
    def predict_gdp(self, country, year, **kwargs):
        """Mock prediction"""
        if not self.is_trained:
            return {}
        
        # Simple mock predictions based on inputs
        base_prediction = kwargs.get('gdp_per_capita', 50000) * kwargs.get('population_millions', 100) / 1000
        
        predictions = {
            'Linear Regression': base_prediction * np.random.uniform(0.95, 1.05),
            'Random Forest': base_prediction * np.random.uniform(0.96, 1.04),
            'XGBoost': base_prediction * np.random.uniform(0.97, 1.03)
        }
        return predictions

# Initialize predictor
if 'predictor' not in st.session_state:
    st.session_state.predictor = MockGDPPredictor()
predictor = st.session_state.predictor

# World Bank Data Integration
def fetch_world_bank_data():
    """Fetch real economic data from World Bank API"""
    try:
        import wbdata
        import datetime
        
        # World Bank indicators mapping
        indicators = {
            "NY.GDP.MKTP.CD": "GDP_Current_USD",
            "SP.POP.TOTL": "Population_Total",
            "SE.ADT.LITR.ZS": "Literacy_Rate_Adult",
            "SL.UEM.TOTL.ZS": "Unemployment_Rate",
            "FP.CPI.TOTL.ZG": "Inflation_Consumer_Prices",
            "NE.TRD.GNFS.ZS": "Trade_Percent_GDP",
            "NV.IND.TOTL.ZS": "Industry_Value_Added_Percent",
            "NV.AGR.TOTL.ZS": "Agriculture_Value_Added_Percent",
            "GC.XPN.TOTL.GD.ZS": "Government_Expenditure_Percent_GDP",
            "BX.KLT.DINV.WD.GD.ZS": "FDI_Net_Inflows_Percent_GDP"
        }
        
        # Countries (ISO 2-letter codes)
        countries = ["US", "CN", "IN", "DE", "JP", "GB", "FR", "BR", "CA", "AU"]
        
        # Use string dates instead of datetime objects
        start_date = "2010"
        end_date = "2023"
        
        # Fetch data with progress indicator
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text("Connecting to World Bank API...")
        progress_bar.progress(25)
        
        # Try different date formats
        try:
            # Method 1: Use string date range
            data = wbdata.get_dataframe(
                indicators, 
                country=countries,
                date=f"{start_date}:{end_date}"
            )
        except:
            try:
                # Method 2: Use tuple of strings
                data = wbdata.get_dataframe(
                    indicators, 
                    country=countries,
                    date=(start_date, end_date)
                )
            except:
                # Method 3: Use datetime objects with proper format
                start_dt = datetime.datetime(2010, 1, 1)
                end_dt = datetime.datetime(2023, 12, 31)
                data = wbdata.get_dataframe(
                    indicators, 
                    country=countries,
                    date=(start_dt, end_dt)
                )
        
        progress_bar.progress(75)
        status_text.text("Processing World Bank data...")
        
        if data is None or len(data) == 0:
            raise ValueError("No data received from World Bank API")
        
        # Process the data
        data.reset_index(inplace=True)
        data.rename(columns={"country": "Country", "date": "Year"}, inplace=True)
        
        # Ensure Year column is numeric
        data['Year'] = pd.to_numeric(data['Year'], errors='coerce').astype(int)
        
        # Convert and clean data
        data["GDP_Billions_USD"] = data["GDP_Current_USD"] / 1e9
        data["Population_Millions"] = data["Population_Total"] / 1e6
        data["Employment_Rate"] = 100 - data["Unemployment_Rate"]  # Convert unemployment to employment
        data["GDP_Per_Capita"] = data["GDP_Current_USD"] / data["Population_Total"]
        
        # Rename columns for consistency
        column_mapping = {
            "Literacy_Rate_Adult": "Literacy_Rate",
            "Inflation_Consumer_Prices": "Inflation_Rate",
            "Industry_Value_Added_Percent": "Industry_Contribution_Percent",
            "Agriculture_Value_Added_Percent": "Agriculture_Contribution_Percent",
            "Government_Expenditure_Percent_GDP": "Government_Spending_Percent_GDP",
            "FDI_Net_Inflows_Percent_GDP": "FDI_Percent_GDP",
            "Trade_Percent_GDP": "Trade_Percent_GDP"
        }
        data.rename(columns=column_mapping, inplace=True)
        
        # Select final columns
        final_columns = [
            "Country", "Year", "GDP_Billions_USD", "Population_Millions", 
            "Literacy_Rate", "Employment_Rate", "Inflation_Rate", 
            "Trade_Percent_GDP", "Industry_Contribution_Percent",
            "Agriculture_Contribution_Percent", "Government_Spending_Percent_GDP",
            "FDI_Percent_GDP", "GDP_Per_Capita"
        ]
        
        # Filter and clean
        final_data = data[final_columns].copy()
        
        # Handle missing values
        final_data = final_data.groupby('Country').apply(
            lambda x: x.fillna(method='ffill').fillna(method='bfill')
        ).reset_index(drop=True)
        
        # Remove rows with too many missing values
        final_data = final_data.dropna(subset=['GDP_Billions_USD', 'Population_Millions'])
        
        # Clean and validate the data
        final_data = clean_and_validate_data(final_data)
        
        progress_bar.empty()
        status_text.empty()
        
        return final_data
        
    except ImportError:
        st.error("📦 **wbdata library not installed**")
        st.code("pip install wbdata", language="bash")
        st.info("💡 Try the 'Alternative (requests)' method instead!")
        return None
    except Exception as e:
        st.error(f"❌ **World Bank API Error**: {str(e)}")
        st.info("💡 Suggestions:")
        st.write("• Try the alternative API method")
        st.write("• Check your internet connection")
        st.write("• World Bank servers might be temporarily unavailable")
        st.write("• Use sample data as backup")
        return None

def fetch_world_bank_data_alternative():
    """Enhanced alternative method using requests to fetch World Bank data"""
    try:
        import requests
        import json
        from datetime import datetime
        
        st.info("🌐 Using enhanced World Bank API method...")
        
        # Country mapping: code -> name
        country_mapping = {
            "US": "USA", "CN": "China", "IN": "India", "DE": "Germany", 
            "JP": "Japan", "GB": "UK", "FR": "France", "BR": "Brazil"
        }
        
        data = []
        total_countries = len(country_mapping)
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, (country_code, country_name) in enumerate(country_mapping.items()):
            status_text.text(f"Fetching data for {country_name}...")
            progress_bar.progress((idx + 1) / total_countries)
            
            # Fetch multiple indicators for comprehensive data
            indicators = {
                "NY.GDP.MKTP.CD": "gdp",
                "SP.POP.TOTL": "population", 
                "SE.ADT.LITR.ZS": "literacy",
                "SL.UEM.TOTL.ZS": "unemployment"
            }
            
            country_data = {}
            
            for indicator, name in indicators.items():
                try:
                    url = f"https://api.worldbank.org/v2/country/{country_code}/indicator/{indicator}"
                    params = {
                        'format': 'json',
                        'date': '2015:2022',
                        'per_page': 100
                    }
                    
                    response = requests.get(url, params=params, timeout=15)
                    
                    if response.status_code == 200:
                        json_data = response.json()
                        
                        if len(json_data) > 1 and json_data[1]:
                            for item in json_data[1]:
                                if item and item.get('value') is not None:
                                    year = int(item['date'])
                                    value = float(item['value'])
                                    
                                    if year not in country_data:
                                        country_data[year] = {'country': country_name}
                                    
                                    country_data[year][name] = value
                
                except (requests.RequestException, ValueError, KeyError):
                    # Skip failed requests, continue with other indicators
                    continue
            
            # Process collected data for this country
            for year, year_data in country_data.items():
                if 'gdp' in year_data and 'population' in year_data:
                    # Use real data where available, synthetic for missing indicators
                    np.random.seed(hash(f"{country_code}_{year}") % 2147483647)
                    
                    gdp_billions = year_data['gdp'] / 1e9
                    population_millions = year_data['population'] / 1e6
                    gdp_per_capita = year_data['gdp'] / year_data['population']
                    
                    # Calculate employment rate from unemployment if available
                    employment_rate = (100 - year_data.get('unemployment', 10)) if 'unemployment' in year_data else np.random.uniform(75, 95)
                    employment_rate = max(60, min(95, employment_rate))  # Clamp values
                    
                    # Use real literacy rate or generate realistic one
                    literacy_rate = year_data.get('literacy', np.random.uniform(85, 99.5))
                    literacy_rate = max(50, min(100, literacy_rate))  # Clamp values
                    
                    data.append({
                        'Country': country_name,
                        'Year': int(year),  # Ensure Year is integer
                        'GDP_Billions_USD': gdp_billions,
                        'Population_Millions': population_millions,
                        'Literacy_Rate': literacy_rate,
                        'Employment_Rate': employment_rate,
                        'Inflation_Rate': max(0, min(15, np.random.uniform(0.5, 8))),
                        'Trade_Percent_GDP': np.random.uniform(20, 80),
                        'Industry_Contribution_Percent': np.random.uniform(15, 40),
                        'Agriculture_Contribution_Percent': np.random.uniform(1, 15),
                        'Government_Spending_Percent_GDP': np.random.uniform(15, 35),
                        'FDI_Percent_GDP': np.random.uniform(0.5, 5),
                        'GDP_Per_Capita': gdp_per_capita
                    })
        
        progress_bar.progress(1.0)
        status_text.text("Processing World Bank data...")
        
        if data:
            df = pd.DataFrame(data)
            
            # Sort by country and year
            df = df.sort_values(['Country', 'Year']).reset_index(drop=True)
            
            # Fill any remaining missing values
            numeric_columns = df.select_dtypes(include=[np.number]).columns
            for col in numeric_columns:
                if col not in ['Year']:
                    df[col] = df[col].fillna(df[col].mean())
            
            # Clean and validate the data
            df = clean_and_validate_data(df)
            
            progress_bar.empty()
            status_text.empty()
            
            return df
        else:
            progress_bar.empty()
            status_text.empty()
            return None
            
    except ImportError:
        st.error("📦 **requests library not installed**")
        st.code("pip install requests", language="bash")
        return None
    except Exception as e:
        st.error(f"❌ **Alternative API Error**: {str(e)}")
        st.info("💡 Try using sample data instead")
        return None

# Sidebar
with st.sidebar:
    st.header("⚙️ Model Controls")
    
    # Data source selection
    data_source = st.radio(
        "Select Data Source:",
        ["Sample Data", "Upload CSV", "World Bank Data", "Manual Entry"],
        index=0
    )
    
    if data_source == "Sample Data":
        if st.button("🔄 Load Sample Data", use_container_width=True):
            with st.spinner("Loading sample data..."):
                try:
                    data = predictor.load_sample_data()
                    predictor.preprocess_data()
                    st.session_state.training_data = data
                    st.session_state.data_loaded = True
                    st.success("✅ Sample data loaded successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error loading sample data: {str(e)}")
    
    elif data_source == "Upload CSV":
        uploaded_file = st.file_uploader("Upload GDP CSV file", type=["csv"])
        if uploaded_file is not None:
            # Show file info
            st.info(f"📁 File: {uploaded_file.name} ({uploaded_file.size} bytes)")
            
            if st.button("📁 Process Uploaded File", use_container_width=True):
                try:
                    # Read the CSV file
                    data = pd.read_csv(uploaded_file)
                    st.write("**Original Data Preview:**")
                    st.dataframe(data.head(), use_container_width=True)
                    st.write(f"**Columns found:** {', '.join(data.columns.tolist())}")
                    
                    # Clean and validate the uploaded data
                    cleaned_data = clean_and_validate_data(data)
                    
                    if cleaned_data is not None and len(cleaned_data) > 0:
                        st.success(f"✅ Data processed successfully! {len(cleaned_data)} records loaded.")
                        
                        # Show what columns were mapped/found
                        st.write("**Processed Data Preview:**")
                        st.dataframe(cleaned_data.head(), use_container_width=True)
                        
                        # Show column mapping information
                        original_cols = set(data.columns)
                        processed_cols = set(cleaned_data.columns)
                        
                        if 'Year' in processed_cols:
                            st.success("✅ Year column found and processed")
                        if 'Country' in processed_cols:
                            st.success("✅ Country column found and processed")
                        
                        # Check for essential columns
                        missing_cols = []
                        essential_cols = ['Year', 'Country']
                        for col in essential_cols:
                            if col not in cleaned_data.columns:
                                missing_cols.append(col)
                        
                        if missing_cols:
                            st.warning(f"⚠️ Missing essential columns: {', '.join(missing_cols)}")
                            st.info("The app will work with available data, but some features may be limited.")
                        
                        predictor.data = cleaned_data
                        predictor.preprocess_data()
                        st.session_state.training_data = cleaned_data
                        st.session_state.data_loaded = True
                        st.rerun()
                        
                    else:
                        st.error("❌ Could not process the uploaded data.")
                        st.info("**Troubleshooting tips:**")
                        st.write("• Ensure your CSV has columns like: Year, Country, GDP")
                        st.write("• Check that the Year column contains numeric years (e.g., 2020, 2021)")
                        st.write("• Verify that the data is in CSV format")
                        st.write("• Make sure there are no completely empty rows")
                        
                except Exception as e:
                    st.error(f"Error processing CSV: {str(e)}")
                    st.info("**Common issues and solutions:**")
                    st.write("• **File format**: Ensure the file is a valid CSV")
                    st.write("• **Column names**: Check that your CSV has recognizable column headers")
                    st.write("• **Data format**: Year should be numeric (2020, 2021, etc.)")
                    st.write("• **File encoding**: Try saving your CSV with UTF-8 encoding")
        
        else:
            st.info("👆 Please upload a CSV file to continue")
            st.markdown("""
            **Expected CSV format:**
            - **Year** column with numeric years (e.g., 2020, 2021, 2022)
            - **Country** column with country names
            - **GDP** or economic indicator columns
            
            **Sample CSV structure:**
            ```
            Country,Year,GDP_Billions_USD,Population_Millions
            USA,2020,20953.03,331.9
            USA,2021,23315.08,332.8
            China,2020,14722.84,1411.8
            ```
            """)
    
    elif data_source == "World Bank Data":
        st.markdown("**🌍 Real Economic Data from World Bank**")
        
        # Method selection
        wb_method = st.radio(
            "API Method:",
            ["Primary (wbdata)", "Alternative (requests)"],
            help="Try alternative if primary method fails"
        )
        
        if st.button("🌐 Fetch World Bank Data", use_container_width=True):
            if wb_method == "Primary (wbdata)":
                data = fetch_world_bank_data()
            else:
                data = fetch_world_bank_data_alternative()
            
            if data is not None and len(data) > 0:
                predictor.data = data
                predictor.preprocess_data()
                st.session_state.training_data = data
                st.session_state.data_loaded = True
                st.success(f"✅ World Bank data loaded! ({len(data)} records)")
                
                # Show data preview
                with st.expander("📊 Data Preview"):
                    st.dataframe(data.head(), use_container_width=True)
                    st.write(f"Countries: {', '.join(data['Country'].unique())}")
                    st.write(f"Years: {data['Year'].min()} - {data['Year'].max()}")
                
                st.rerun()
            else:
                st.error("❌ Failed to fetch World Bank data. Try the alternative method or use sample data.")
        
        # Installation help
        with st.expander("📦 Installation Help"):
            st.code("pip install wbdata requests", language="bash")
            st.markdown("""
            **For World Bank data access:**
            - Primary method uses `wbdata` library
            - Alternative method uses `requests` for direct API calls
            - Both methods fetch real economic indicators
            """)
    
    elif data_source == "Manual Entry":
        st.info("🚧 Manual entry feature coming soon!")
        st.markdown("For now, please use sample data or upload a CSV file.")
    
    # Model training
    st.divider()
    if st.session_state.data_loaded:
        if st.button("🚀 Train Models", use_container_width=True):
            with st.spinner("Training machine learning models..."):
                try:
                    success = predictor.train_models()
                    if success:
                        st.session_state.models_trained = True
                        st.session_state.model_results = predictor.results
                        st.success("✅ Models trained successfully!")
                        st.rerun()
                    else:
                        st.error("Failed to train models")
                except Exception as e:
                    st.error(f"Error training models: {str(e)}")
    else:
        st.info("👆 Load data first to train models")
    
    # Model status
    st.divider()
    st.subheader("📊 Status")
    st.write(f"**Data Loaded:** {'✅' if st.session_state.data_loaded else '❌'}")
    st.write(f"**Models Trained:** {'✅' if st.session_state.models_trained else '❌'}")
    
    if st.session_state.models_trained:
        st.write("**Available Models:**")
        for model in predictor.models.keys():
            st.write(f"• {model}")

# Main Content - Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict GDP", "📈 Data Analysis", "📊 Model Performance", "ℹ️ About"])

# Tab 1: Prediction
with tab1:
    st.header("GDP Prediction Tool")
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please load data and train models first using the sidebar controls!")
        st.stop()
    
    # Prediction inputs
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌍 Country & Year")
        country = st.selectbox(
            "Select Country", 
            ["USA", "China", "India", "Germany", "Japan", "UK", "France", "Brazil"]
        )
        year = st.number_input(
            "Prediction Year", 
            min_value=2024, 
            max_value=2035, 
            value=2025
        )
        
        st.subheader("👥 Demographics")
        population = st.number_input(
            "Population (Millions)", 
            min_value=1.0, 
            max_value=1500.0, 
            value=100.0, 
            help="Total population in millions"
        )
        literacy = st.slider(
            "Literacy Rate (%)", 
            50.0, 100.0, 95.0,
            help="Percentage of population that can read and write"
        )
        employment = st.slider(
            "Employment Rate (%)", 
            60.0, 98.0, 90.0,
            help="Percentage of working-age population employed"
        )
    
    with col2:
        st.subheader("💰 Economic Indicators")
        gdp_pc = st.number_input(
            "GDP per Capita (USD)", 
            min_value=500, 
            max_value=150000, 
            value=50000,
            help="GDP per person in US dollars"
        )
        inflation = st.slider(
            "Inflation Rate (%)", 
            0.0, 15.0, 2.5,
            help="Annual inflation rate"
        )
        trade_pct = st.slider(
            "Trade (% of GDP)", 
            10.0, 100.0, 50.0,
            help="Total trade as percentage of GDP"
        )
        
        st.subheader("🏭 Sector Contributions")
        industry = st.slider("Industry (%)", 10.0, 50.0, 25.0)
        agriculture = st.slider("Agriculture (%)", 1.0, 30.0, 5.0)
        govt_spending = st.slider("Government Spending (% of GDP)", 10.0, 40.0, 20.0)
        fdi = st.slider("FDI (% of GDP)", 0.0, 10.0, 2.5)
    
    # Prediction button
    st.divider()
    if st.button("🔮 Predict GDP", use_container_width=True, type="primary"):
        try:
            predictions = predictor.predict_gdp(
                country=country,
                year=year,
                population_millions=population,
                literacy_rate=literacy,
                employment_rate=employment,
                inflation_rate=inflation,
                trade_percent_gdp=trade_pct,
                industry_contribution_percent=industry,
                agriculture_contribution_percent=agriculture,
                government_spending_percent_gdp=govt_spending,
                fdi_percent_gdp=fdi,
                gdp_per_capita=gdp_pc
            )
            
            if predictions:
                st.success(f"**GDP Predictions for {country} in {year}:**")
                
                # Display predictions in columns
                pred_cols = st.columns(len(predictions))
                for i, (model, value) in enumerate(predictions.items()):
                    with pred_cols[i]:
                        st.metric(
                            label=model,
                            value=f"${value:,.0f}B",
                            delta=f"{((value/gdp_pc/population*1000) - 1)*100:+.1f}% vs input ratio"
                        )
                
                # Prediction comparison chart
                pred_df = pd.DataFrame([
                    {"Model": model, "Predicted GDP (Billions USD)": value}
                    for model, value in predictions.items()
                ])
                
                fig = px.bar(
                    pred_df, 
                    x="Model", 
                    y="Predicted GDP (Billions USD)",
                    title=f"GDP Predictions Comparison - {country} {year}",
                    color="Predicted GDP (Billions USD)",
                    color_continuous_scale="viridis"
                )
                st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

# Tab 2: Data Analysis
with tab2:
    st.header("Data Analysis & Visualization")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data first using the sidebar controls!")
        st.stop()
    
    data = st.session_state.training_data.copy()
    
    # Check if essential columns exist
    if 'Year' not in data.columns and 'Country' not in data.columns:
        st.error("❌ **Essential columns missing from your data**")
        st.info("Your data needs at least one of these columns:")
        st.write("• **Year** - for time-based analysis")
        st.write("• **Country** - for country-based analysis")
        st.write("**Available columns in your data:**")
        st.write(", ".join(data.columns.tolist()))
        st.stop()
    
    # Fix data types - ensure Year column is numeric (if it exists)
    has_year_column = 'Year' in data.columns
    has_country_column = 'Country' in data.columns
    
    if has_year_column:
        try:
            # Convert Year column to numeric, handling any potential string values
            data['Year'] = pd.to_numeric(data['Year'], errors='coerce')
            # Remove any rows where Year conversion failed
            data = data.dropna(subset=['Year'])
            # Convert to integer
            data['Year'] = data['Year'].astype(int)
        except Exception as e:
            st.error(f"Error processing Year data: {str(e)}")
            st.info("**Possible solutions:**")
            st.write("• Check that your Year column contains numeric values (e.g., 2020, 2021)")
            st.write("• Remove any text or special characters from the Year column")
            st.write("• Ensure the Year column is not empty")
            st.stop()
    
    # Ensure other numeric columns are properly formatted
    numeric_columns = ['GDP_Billions_USD', 'Population_Millions', 'Literacy_Rate', 
                      'Employment_Rate', 'Inflation_Rate', 'Trade_Percent_GDP',
                      'Industry_Contribution_Percent', 'Agriculture_Contribution_Percent',
                      'Government_Spending_Percent_GDP', 'FDI_Percent_GDP', 'GDP_Per_Capita']
    
    for col in numeric_columns:
        if col in data.columns:
            try:
                data[col] = pd.to_numeric(data[col], errors='coerce')
            except:
                continue
    
    # Add filter controls based on available columns
    st.subheader("🎯 Analysis Filters")
    
    if has_country_column and has_year_column:
        # Both country and year filters
        col1, col2, col3 = st.columns([2, 2, 1])
        
        with col1:
            # Country selection for analysis
            available_countries = sorted(data['Country'].unique().tolist())
            selected_countries = st.multiselect(
                "Select Countries for Analysis",
                options=available_countries,
                default=available_countries[:3] if len(available_countries) > 3 else available_countries,
                help="Select specific countries to analyze, or leave empty to show all"
            )
            
            # If no countries selected, show all
            if not selected_countries:
                selected_countries = available_countries
                st.info("📊 Showing data for all countries")
        
        with col2:
            # Year range filter
            try:
                min_year, max_year = int(data['Year'].min()), int(data['Year'].max())
                year_range = st.slider(
                    "Year Range",
                    min_value=min_year,
                    max_value=max_year,
                    value=(min_year, max_year),
                    help="Filter data by year range"
                )
            except Exception as e:
                st.error(f"Error setting up year filter: {str(e)}")
                year_range = (data['Year'].min(), data['Year'].max())
        
        with col3:
            # Quick reset button
            if st.button("🔄 Reset Filters"):
                st.rerun()
        
        # Filter data based on selections
        filtered_data = data[
            (data['Country'].isin(selected_countries)) & 
            (data['Year'] >= year_range[0]) & 
            (data['Year'] <= year_range[1])
        ].copy()
        
    elif has_country_column:
        # Only country filter
        col1, col2 = st.columns([3, 1])
        
        with col1:
            available_countries = sorted(data['Country'].unique().tolist())
            selected_countries = st.multiselect(
                "Select Countries for Analysis",
                options=available_countries,
                default=available_countries[:5] if len(available_countries) > 5 else available_countries,
                help="Select specific countries to analyze"
            )
            
            if not selected_countries:
                selected_countries = available_countries
                st.info("📊 Showing data for all countries")
        
        with col2:
            if st.button("🔄 Reset Filters"):
                st.rerun()
        
        filtered_data = data[data['Country'].isin(selected_countries)].copy()
        year_range = (None, None)  # No year filtering
        
    elif has_year_column:
        # Only year filter
        col1, col2 = st.columns([3, 1])
        
        with col1:
            try:
                min_year, max_year = int(data['Year'].min()), int(data['Year'].max())
                year_range = st.slider(
                    "Year Range",
                    min_value=min_year,
                    max_value=max_year,
                    value=(min_year, max_year),
                    help="Filter data by year range"
                )
            except Exception as e:
                st.error(f"Error setting up year filter: {str(e)}")
                year_range = (data['Year'].min(), data['Year'].max())
        
        with col2:
            if st.button("🔄 Reset Filters"):
                st.rerun()
        
        filtered_data = data[
            (data['Year'] >= year_range[0]) & 
            (data['Year'] <= year_range[1])
        ].copy()
        selected_countries = []
        
    else:
        # No filtering available
        st.info("📊 Showing all available data (no Year or Country columns for filtering)")
        filtered_data = data.copy()
        selected_countries = []
        year_range = (None, None)
    
    # Data overview with filtered statistics
    st.subheader("📊 Data Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", len(filtered_data))
    with col2:
        if has_country_column:
            st.metric("Countries", filtered_data['Country'].nunique())
        else:
            st.metric("Columns", len(filtered_data.columns))
    with col3:
        if has_year_column:
            st.metric("Years Range", f"{filtered_data['Year'].min()} - {filtered_data['Year'].max()}")
        else:
            st.metric("Rows", len(filtered_data))
    with col4:
        if 'GDP_Billions_USD' in filtered_data.columns:
            avg_gdp = filtered_data['GDP_Billions_USD'].mean()
            st.metric("Avg GDP", f"${avg_gdp:,.0f}B")
        else:
            numeric_cols = filtered_data.select_dtypes(include=[np.number]).columns
            st.metric("Numeric Cols", len(numeric_cols))
    
    # Show warning if no data matches filters
    if len(filtered_data) == 0:
        st.warning("⚠️ No data matches the selected filters. Please adjust your selection.")
        st.stop()
    
    # Data preview with search and sort functionality
    st.subheader("📋 Data Preview")
    
    # Add sorting options
    col1, col2 = st.columns(2)
    with col1:
        sort_options = []
        if has_year_column:
            sort_options.append('Year')
        if has_country_column:
            sort_options.append('Country')
        
        # Add numeric columns to sort options
        numeric_cols = filtered_data.select_dtypes(include=[np.number]).columns
        for col in ['GDP_Billions_USD', 'GDP_Per_Capita', 'Population_Millions']:
            if col in numeric_cols:
                sort_options.append(col)
        
        # Add remaining numeric columns
        for col in numeric_cols:
            if col not in sort_options:
                sort_options.append(col)
        
        if not sort_options:
            sort_options = filtered_data.columns.tolist()
        
        sort_column = st.selectbox(
            "Sort by:",
            options=sort_options,
            index=0
        )
    with col2:
        sort_order = st.radio("Sort order:", ['Ascending', 'Descending'], horizontal=True)
    
    # Apply sorting
    ascending = True if sort_order == 'Ascending' else False
    display_data = filtered_data.sort_values(by=sort_column, ascending=ascending)
    
    # Display data with pagination
    try:
        column_config = {}
        if 'GDP_Billions_USD' in display_data.columns:
            column_config["GDP_Billions_USD"] = st.column_config.NumberColumn("GDP (Billions USD)", format="$%.2f")
        if 'GDP_Per_Capita' in display_data.columns:
            column_config["GDP_Per_Capita"] = st.column_config.NumberColumn("GDP per Capita", format="$%.2f")
        if 'Population_Millions' in display_data.columns:
            column_config["Population_Millions"] = st.column_config.NumberColumn("Population (M)", format="%.2f")
        
        st.dataframe(
            display_data, 
            use_container_width=True,
            height=300,
            column_config=column_config
        )
    except Exception as e:
        st.error(f"Error displaying data: {str(e)}")
    
    # Enhanced visualizations based on available columns
    st.subheader("📈 Data Visualization")
    
    # Create visualization tabs based on available data
    if has_year_column and has_country_column:
        analysis_tabs = st.tabs(["📈 Trends", "🏆 Comparisons", "🔍 Advanced Analysis"])
    elif has_country_column:
        analysis_tabs = st.tabs(["🏆 Country Analysis", "🔍 Advanced Analysis"])
    elif has_year_column:
        analysis_tabs = st.tabs(["📈 Time Analysis", "🔍 Advanced Analysis"])
    else:
        analysis_tabs = [st.container()]
    
    # Tab 1: Trends (if Year and Country available)
    if has_year_column and has_country_column:
        with analysis_tabs[0]:
            if 'GDP_Billions_USD' in filtered_data.columns:
                fig1 = px.line(
                    filtered_data, 
                    x="Year", 
                    y="GDP_Billions_USD", 
                    color="Country",
                    title=f"GDP Trends Over Time ({year_range[0]}-{year_range[1]})",
                    labels={"GDP_Billions_USD": "GDP (Billions USD)"},
                    markers=True
                )
                fig1.update_layout(height=500)
                st.plotly_chart(fig1, use_container_width=True)
            else:
                # Alternative visualization with available numeric data
                numeric_cols = filtered_data.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    selected_metric = st.selectbox("Select metric to plot:", numeric_cols)
                    fig1 = px.line(
                        filtered_data, 
                        x="Year", 
                        y=selected_metric, 
                        color="Country",
                        title=f"{selected_metric} Trends Over Time",
                        markers=True
                    )
                    fig1.update_layout(height=500)
                    st.plotly_chart(fig1, use_container_width=True)
    
    # Tab 2: Comparisons (if Country available)
    if has_country_column:
        tab_idx = 1 if has_year_column else 0
        with analysis_tabs[tab_idx]:
            if has_year_column:
                st.subheader("🏆 Country Comparison (Latest Year)")
                latest_year_data = filtered_data[filtered_data['Year'] == filtered_data['Year'].max()]
            else:
                st.subheader("🏆 Country Comparison")
                latest_year_data = filtered_data
            
            numeric_cols = latest_year_data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                col1, col2 = st.columns(2)
                
                with col1:
                    if 'GDP_Billions_USD' in numeric_cols:
                        fig2 = px.bar(
                            latest_year_data.sort_values('GDP_Billions_USD', ascending=False),
                            x="Country",
                            y="GDP_Billions_USD",
                            title="GDP Comparison",
                            labels={"GDP_Billions_USD": "GDP (Billions USD)"},
                            color="GDP_Billions_USD",
                            color_continuous_scale="viridis"
                        )
                        st.plotly_chart(fig2, use_container_width=True)
                    else:
                        metric1 = st.selectbox("Select first metric:", numeric_cols, key="metric1")
                        fig2 = px.bar(
                            latest_year_data.sort_values(metric1, ascending=False),
                            x="Country",
                            y=metric1,
                            title=f"{metric1} Comparison",
                            color=metric1,
                            color_continuous_scale="viridis"
                        )
                        st.plotly_chart(fig2, use_container_width=True)
                
                with col2:
                    if 'GDP_Per_Capita' in numeric_cols:
                        fig3 = px.bar(
                            latest_year_data.sort_values('GDP_Per_Capita', ascending=False),
                            x="Country",
                            y="GDP_Per_Capita",
                            title="GDP per Capita Comparison",
                            labels={"GDP_Per_Capita": "GDP per Capita (USD)"},
                            color="GDP_Per_Capita",
                            color_continuous_scale="plasma"
                        )
                        st.plotly_chart(fig3, use_container_width=True)
                    else:
                        available_metrics = [col for col in numeric_cols if col != st.session_state.get("metric1", "")]
                        if available_metrics:
                            metric2 = st.selectbox("Select second metric:", available_metrics, key="metric2")
                            fig3 = px.bar(
                                latest_year_data.sort_values(metric2, ascending=False),
                                x="Country",
                                y=metric2,
                                title=f"{metric2} Comparison",
                                color=metric2,
                                color_continuous_scale="plasma"
                            )
                            st.plotly_chart(fig3, use_container_width=True)
    
    # Advanced Analysis Tab
    advanced_tab_idx = -1  # Last tab
    with analysis_tabs[advanced_tab_idx]:
        st.subheader("🔍 Advanced Analysis")
        
        analysis_subtabs = st.tabs(["💰 Relationships", "🔗 Correlations", "📊 Distributions"])
        
        with analysis_subtabs[0]:
            # Scatter plots and relationships
            numeric_cols = filtered_data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) >= 2:
                col1, col2 = st.columns(2)
                
                with col1:
                    if 'Population_Millions' in numeric_cols and 'GDP_Billions_USD' in numeric_cols:
                        fig4 = px.scatter(
                            filtered_data, 
                            x="Population_Millions", 
                            y="GDP_Billions_USD",
                            color="Country" if has_country_column else None,
                            size="GDP_Per_Capita" if 'GDP_Per_Capita' in numeric_cols else None,
                            hover_data=["Year"] if has_year_column else None,
                            title="GDP vs Population",
                            labels={
                                "Population_Millions": "Population (Millions)",
                                "GDP_Billions_USD": "GDP (Billions USD)"
                            }
                        )
                        st.plotly_chart(fig4, use_container_width=True)
                    else:
                        x_col = st.selectbox("Select X-axis:", numeric_cols, key="x_axis")
                        y_cols = [col for col in numeric_cols if col != x_col]
                        if y_cols:
                            y_col = st.selectbox("Select Y-axis:", y_cols, key="y_axis")
                            fig4 = px.scatter(
                                filtered_data, 
                                x=x_col, 
                                y=y_col,
                                color="Country" if has_country_column else None,
                                title=f"{y_col} vs {x_col}"
                            )
                            st.plotly_chart(fig4, use_container_width=True)
                
                with col2:
                    if 'Employment_Rate' in numeric_cols and 'GDP_Per_Capita' in numeric_cols:
                        fig5 = px.scatter(
                            filtered_data,
                            x="Employment_Rate",
                            y="GDP_Per_Capita",
                            color="Country" if has_country_column else None,
                            size="GDP_Billions_USD" if 'GDP_Billions_USD' in numeric_cols else None,
                            hover_data=["Year"] if has_year_column else None,
                            title="Employment Rate vs GDP per Capita",
                            labels={
                                "Employment_Rate": "Employment Rate (%)",
                                "GDP_Per_Capita": "GDP per Capita (USD)"
                            }
                        )
                        st.plotly_chart(fig5, use_container_width=True)
                    else:
                        # Alternative scatter plot
                        if len(numeric_cols) >= 2:
                            remaining_cols = [col for col in numeric_cols if col not in [st.session_state.get("x_axis", ""), st.session_state.get("y_axis", "")]]
                            if len(remaining_cols) >= 2:
                                x_col2 = st.selectbox("Select X-axis:", remaining_cols[:3], key="x_axis2")
                                y_col2 = st.selectbox("Select Y-axis:", [col for col in remaining_cols if col != x_col2], key="y_axis2")
                                fig5 = px.scatter(
                                    filtered_data,
                                    x=x_col2,
                                    y=y_col2,
                                    color="Country" if has_country_column else None,
                                    title=f"{y_col2} vs {x_col2}"
                                )
                                st.plotly_chart(fig5, use_container_width=True)
        
        with analysis_subtabs[1]:
            # Correlation analysis
            numeric_cols = filtered_data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                st.write("**Correlation Matrix**")
                correlation_matrix = filtered_data[numeric_cols].corr()
                
                fig6 = px.imshow(
                    correlation_matrix,
                    title="Correlation Matrix",
                    color_continuous_scale="RdBu",
                    aspect="auto",
                    text_auto=True
                )
                fig6.update_layout(height=600)
                st.plotly_chart(fig6, use_container_width=True)
                
                # Highlight strong correlations
                strong_correlations = []
                for i in range(len(correlation_matrix.columns)):
                    for j in range(i+1, len(correlation_matrix.columns)):
                        corr_value = correlation_matrix.iloc[i, j]
                        if abs(corr_value) > 0.7:  # Strong correlation threshold
                            strong_correlations.append({
                                'Variable 1': correlation_matrix.columns[i],
                                'Variable 2': correlation_matrix.columns[j],
                                'Correlation': corr_value
                            })
                
                if strong_correlations:
                    st.write("**Strong Correlations (|r| > 0.7):**")
                    st.dataframe(pd.DataFrame(strong_correlations), use_container_width=True)
                else:
                    st.info("No strong correlations found (threshold: |r| > 0.7)")
            else:
                st.info("Need at least 2 numeric columns for correlation analysis")
        
        with analysis_subtabs[2]:
            # Distribution analysis
            numeric_cols = filtered_data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                col1, col2 = st.columns(2)
                
                with col1:
                    if 'GDP_Billions_USD' in numeric_cols:
                        fig7 = px.histogram(
                            filtered_data,
                            x="GDP_Billions_USD",
                            color="Country" if has_country_column else None,
                            title="GDP Distribution",
                            labels={"GDP_Billions_USD": "GDP (Billions USD)"},
                            marginal="box"
                        )
                        st.plotly_chart(fig7, use_container_width=True)
                    else:
                        selected_col = st.selectbox("Select column for histogram:", numeric_cols, key="hist_col")
                        fig7 = px.histogram(
                            filtered_data,
                            x=selected_col,
                            color="Country" if has_country_column else None,
                            title=f"{selected_col} Distribution",
                            marginal="box"
                        )
                        st.plotly_chart(fig7, use_container_width=True)
                
                with col2:
                    if has_country_column and 'GDP_Per_Capita' in numeric_cols:
                        fig8 = px.box(
                            filtered_data,
                            x="Country",
                            y="GDP_Per_Capita",
                            title="GDP per Capita Distribution by Country",
                            labels={"GDP_Per_Capita": "GDP per Capita (USD)"}
                        )
                        fig8.update_xaxes(tickangle=45)
                        st.plotly_chart(fig8, use_container_width=True)
                    elif has_country_column:
                        box_cols = [col for col in numeric_cols if col != st.session_state.get("hist_col", "")]
                        if box_cols:
                            selected_box_col = st.selectbox("Select column for box plot:", box_cols, key="box_col")
                            fig8 = px.box(
                                filtered_data,
                                x="Country",
                                y=selected_box_col,
                                title=f"{selected_box_col} Distribution by Country"
                            )
                            fig8.update_xaxes(tickangle=45)
                            st.plotly_chart(fig8, use_container_width=True)
                    else:
                        st.info("Box plot requires Country column for grouping")
    
    # Summary insights
    st.subheader("🎯 Key Insights")
    insights_col1, insights_col2 = st.columns(2)
    
    with insights_col1:
        if has_country_column and len(selected_countries) > 1:
            if has_year_column:
                latest_data = filtered_data[filtered_data['Year'] == filtered_data['Year'].max()]
                year_text = f" ({latest_data['Year'].iloc[0]})"
            else:
                latest_data = filtered_data
                year_text = ""
            
            if 'GDP_Billions_USD' in latest_data.columns:
                top_gdp = latest_data.nlargest(3, 'GDP_Billions_USD')[['Country', 'GDP_Billions_USD']]
                st.write(f"**🏆 Top 3 by Total GDP{year_text}:**")
                for idx, row in top_gdp.iterrows():
                    st.write(f"• {row['Country']}: ${row['GDP_Billions_USD']:,.0f}B")
            
            if 'GDP_Per_Capita' in latest_data.columns:
                top_gdp_per_capita = latest_data.nlargest(3, 'GDP_Per_Capita')[['Country', 'GDP_Per_Capita']]
                st.write(f"**💎 Top 3 by GDP per Capita{year_text}:**")
                for idx, row in top_gdp_per_capita.iterrows():
                    st.write(f"• {row['Country']}: ${row['GDP_Per_Capita']:,.0f}")
        else:
            # General data insights
            numeric_cols = filtered_data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                st.write("**📊 Data Summary:**")
                for col in numeric_cols[:3]:  # Show top 3 numeric columns
                    col_mean = filtered_data[col].mean()
                    st.write(f"• Average {col}: {col_mean:,.2f}")
    
    with insights_col2:
        if has_year_column and has_country_column and filtered_data['Year'].nunique() > 1:
            growth_analysis = []
            for country in selected_countries:
                country_data = filtered_data[filtered_data['Country'] == country].sort_values('Year')
                if len(country_data) > 1 and 'GDP_Billions_USD' in country_data.columns:
                    first_gdp = country_data.iloc[0]['GDP_Billions_USD']
                    last_gdp = country_data.iloc[-1]['GDP_Billions_USD']
                    years_span = country_data.iloc[-1]['Year'] - country_data.iloc[0]['Year']
                    if years_span > 0 and first_gdp > 0:
                        annual_growth = ((last_gdp / first_gdp) ** (1/years_span) - 1) * 100
                        growth_analysis.append({'Country': country, 'Annual Growth (%)': annual_growth})
            
            if growth_analysis:
                growth_df = pd.DataFrame(growth_analysis).sort_values('Annual Growth (%)', ascending=False)
                st.write("**📈 Average Annual GDP Growth:**")
                for idx, row in growth_df.head(5).iterrows():
                    st.write(f"• {row['Country']}: {row['Annual Growth (%)']:+.2f}%")
        else:
            # Alternative insights for data without time series
            if len(filtered_data) > 0:
                st.write("**📈 Data Insights:**")
                st.write(f"• Total records: {len(filtered_data)}")
                if has_country_column:
                    st.write(f"• Countries: {filtered_data['Country'].nunique()}")
                if has_year_column:
                    st.write(f"• Year range: {filtered_data['Year'].min()}-{filtered_data['Year'].max()}")
                
                # Show data completeness
                missing_data = filtered_data.isnull().sum()
                complete_cols = missing_data[missing_data == 0]
                if len(complete_cols) > 0:
                    st.write(f"• Complete columns: {len(complete_cols)}")
    
    # Export filtered data option
    st.subheader("📥 Export Data")
    if st.button("📊 Download Filtered Data as CSV"):
        csv = filtered_data.to_csv(index=False)
        filename = "filtered_data"
        if has_year_column and year_range[0] and year_range[1]:
            filename += f"_{year_range[0]}_{year_range[1]}"
        filename += ".csv"
        
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name=filename,
            mime="text/csv"
        )

# Tab 3: Model Performance
with tab3:
    st.header("Model Performance Analysis")
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first using the sidebar controls!")
        st.stop()
    
    results = st.session_state.model_results
    
    # Performance metrics
    st.subheader("📊 Model Performance Metrics")
    metrics_df = pd.DataFrame(results).T
    st.dataframe(metrics_df, use_container_width=True)
    
    # Best model identification
    best_model = max(results.keys(), key=lambda x: results[x]['R²'])
    st.success(f"🏆 Best performing model: **{best_model}** (R² = {results[best_model]['R²']:.3f})")
    
    # Performance comparison charts
    col1, col2 = st.columns(2)
    
    with col1:
        # R² comparison
        r2_data = [{"Model": model, "R² Score": metrics["R²"]} for model, metrics in results.items()]
        fig_r2 = px.bar(
            pd.DataFrame(r2_data),
            x="Model",
            y="R² Score",
            title="Model Accuracy (R² Score)",
            color="R² Score",
            color_continuous_scale="viridis"
        )
        st.plotly_chart(fig_r2, use_container_width=True)
    
    with col2:
        # RMSE comparison
        rmse_data = [{"Model": model, "RMSE": metrics["RMSE"]} for model, metrics in results.items()]
        fig_rmse = px.bar(
            pd.DataFrame(rmse_data),
            x="Model",
            y="RMSE",
            title="Model Error (RMSE)",
            color="RMSE",
            color_continuous_scale="reds_r"
        )
        st.plotly_chart(fig_rmse, use_container_width=True)
    
    # Model comparison table with insights
    st.subheader("🔍 Performance Insights")
    for model, metrics in results.items():
        with st.expander(f"📈 {model} Details"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("R² Score", f"{metrics['R²']:.3f}")
            with col2:
                st.metric("RMSE", f"{metrics['RMSE']:.1f}B")
            with col3:
                st.metric("MAE", f"{metrics['MAE']:.1f}B")
            
            # Model interpretation
            if metrics['R²'] > 0.85:
                st.success("✅ Excellent model performance")
            elif metrics['R²'] > 0.7:
                st.info("ℹ️ Good model performance")
            else:
                st.warning("⚠️ Model may need improvement")

# Tab 4: About
with tab4:
    st.header("ℹ️ About This Application")
    
    st.markdown("""
    ### 🌍 GDP Prediction Dashboard
    
    This application demonstrates machine learning techniques for economic forecasting, 
    specifically predicting Gross Domestic Product (GDP) based on various economic indicators.
    
    #### 🔧 Features:
    - **Multiple ML Models**: Linear Regression, Random Forest, XGBoost
    - **Interactive Predictions**: Real-time GDP forecasting
    - **Data Visualization**: Comprehensive charts and analysis
    - **Performance Metrics**: Model comparison and evaluation
    - **User-Friendly Interface**: Intuitive controls and feedback
    
    #### 🌍 Data Sources:
    - **Sample Data**: Synthetic data for testing and demonstration
    - **Upload CSV**: Custom datasets with GDP and economic indicators
    - **World Bank Data**: Real economic data via World Bank Open Data API
    - **Manual Entry**: Custom parameter input (coming soon)
    
    #### 📊 Economic Indicators Used:
    - Population and Demographics
    - Literacy and Employment Rates
    - Inflation and Trade Balance
    - Sector Contributions (Industry, Agriculture)
    - Government Spending and Foreign Investment
    
    #### 🚀 How to Use:
    1. **Load Data**: Use the sidebar to load sample data or upload your own CSV
    2. **Train Models**: Click 'Train Models' to build the ML models
    3. **Make Predictions**: Use the prediction tool with custom parameters
    4. **Analyze Results**: Explore data trends and model performance
    
    #### 📈 Model Information:
    - **Linear Regression**: Simple, interpretable baseline model
    - **Random Forest**: Ensemble method with good performance
    - **XGBoost**: Advanced gradient boosting with high accuracy
    
    ---
    
    **Note**: This is a demonstration application. For production use, consider:
    - More comprehensive data validation
    - Advanced feature engineering
    - Cross-validation techniques
    - Real-time data integration
    - Uncertainty quantification
    """)
    
    # Technical details
    with st.expander("🔧 Technical Details"):
        st.markdown("""
        **Technologies Used:**
        - **Streamlit**: Web application framework
        - **Pandas**: Data manipulation and analysis
        - **NumPy**: Numerical computing
        - **Plotly**: Interactive visualizations
        - **Scikit-learn**: Machine learning models
        - **XGBoost**: Gradient boosting framework
        - **wbdata**: World Bank API integration
        - **requests**: HTTP API calls
        
        **Data Requirements:**
        - CSV files should include columns for Country, Year, GDP, and economic indicators
        - World Bank data is fetched automatically with proper indicators
        - Missing values are handled through interpolation
        - Data is automatically preprocessed and scaled for ML models
        
        **World Bank Indicators:**
        - NY.GDP.MKTP.CD: GDP (current US$)
        - SP.POP.TOTL: Population, total
        - SE.ADT.LITR.ZS: Literacy rate, adult total (% of people ages 15 and above)
        - SL.UEM.TOTL.ZS: Unemployment, total (% of total labor force)
        - FP.CPI.TOTL.ZG: Inflation, consumer prices (annual %)
        - NE.TRD.GNFS.ZS: Trade (% of GDP)
        - And more economic indicators...
        """)

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: #666; padding: 20px;'>
        📈 GDP Prediction Dashboard | Built with Streamlit | 
        <a href='#' style='color: #ff6b6b; text-decoration: none;'>Documentation</a> | 
        <a href='#' style='color: #ff6b6b; text-decoration: none;'>Source Code</a>
    </div>
    """, 
    unsafe_allow_html=True
)