import streamlit as st
import plotly.express as px
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from mpl_toolkits.mplot3d import Axes3D
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


# Page configuration
st.set_page_config(page_title="🌳EnviroAssess", layout="wide")


st.markdown("<br>", unsafe_allow_html=True)

# Title and Styling
st.markdown("<h1 style='text-align: center; color: #006400;'>💡Environmental Impact Assessment Dashboard</h1>", unsafe_allow_html=True)
st.markdown('<style>div.block-container{padding-top:2rem;}</style>', unsafe_allow_html=True)

# To handle the file upload
uploaded_file = st.file_uploader(" ", type=["csv", "txt", "xlsx", "xls"])

if uploaded_file is not None:
    filename = uploaded_file.name
    st.write(f"File uploaded: {filename}")
    df = pd.read_csv(uploaded_file, encoding="ISO-8859-1")  # Use the file object directly
else:
    # Load a default file if no file is uploaded
    os.chdir(r"C:\Users\USER\Downloads\Md\Md")
    df = pd.read_csv("owid_co2_data.csv", encoding="ISO-8859-1")
    
    
# Sidebar for navigation
tab = st.sidebar.selectbox("Select a tab", ["Overview", "Statistical Analysis", "Linear Regression", "Random Forest", "Gradient Boosting"])


# Calculate the percentage of null values in each column
null_percentage = df.isnull().sum() / len(df) * 100



df.sort_values(by='year', inplace=True)

df.reset_index(drop=True, inplace=True)
df.sort_values(by=['year','co2'], inplace=True)

df['year_1'] = pd.to_datetime(df['year'], format='%Y')
    
    
    ###############################
    
# Statistical Analysis Tab
if tab == "Statistical Analysis":
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("## Statistical Analysis")
    
    # Sort data by year
    df.sort_values(by='year', inplace=True)
    df['year_1'] = pd.to_datetime(df['year'], format='%Y')

    # Filter data for years from 1980 onwards
    data_filtered = df[df['year_1'].dt.year >= 1980]

    # CO2 Emissions by Country
    st.markdown("### CO2 Emissions by Country")
    co2_by_country = data_filtered.groupby('country')['co2'].sum()
    total_co2 = co2_by_country.sum()
    co2_percentage = (co2_by_country / total_co2) * 100
    co2_percentage = co2_percentage.sort_values(ascending=False)
    top_20_co2_percentage = co2_percentage.head(20)

    # Create the plot
    plt.figure(figsize=(12, 8))
    bars = plt.barh(top_20_co2_percentage.index, top_20_co2_percentage, color='skyblue')
    plt.title("Top 20 Countries by Percentage of CO2 Emissions", fontsize=16)
    plt.xlabel('Percentage of CO2 Emissions', fontsize=14)
    plt.ylabel('Country', fontsize=14)
    plt.gca().invert_yaxis()
    for bar in bars:
        width = bar.get_width()
        label_x_pos = width + 0.2
        plt.text(label_x_pos, bar.get_y() + bar.get_height()/2, f'{width:.2f}%', va='center', ha='left')
    st.pyplot(plt)
    st.markdown("<br>", unsafe_allow_html=True)  # Add space after the first analysis

    # CO2 Emissions Trends by Sector
    st.markdown("### CO2 Emissions Trends by Sector")
    sector_columns = ['coal_co2', 'oil_co2', 'gas_co2', 'cement_co2', 'flaring_co2', 'other_industry_co2']
    data_melted = pd.melt(df, id_vars=['year_1'], value_vars=sector_columns, var_name='sector', value_name='co2_emissions')
    co2_by_sector_year = data_melted.groupby(['sector', 'year_1'])['co2_emissions'].sum().reset_index()
    co2_by_sector_year.columns = ['Sector', 'Year', 'Total_CO2']

    plt.figure(figsize=(14, 8))
    for sector in co2_by_sector_year['Sector'].unique():
        sector_data = co2_by_sector_year[co2_by_sector_year['Sector'] == sector]
        plt.plot(sector_data['Year'], sector_data['Total_CO2'], marker='o', linestyle='-', label=sector)
    plt.title('CO2 Emissions Trends by Sector (1980 - Present)', fontsize=16)
    plt.xlabel('Year', fontsize=14)
    plt.ylabel('Total CO2 Emissions (million tonnes)', fontsize=14)
    plt.legend(title='Sector')
    st.pyplot(plt)
    st.markdown("<br>", unsafe_allow_html=True)  # Add space after the second analysis

    # CO2 Per Capita Choropleth Map
    st.markdown("### Per Capita CO2 Emissions Map")
    df['year_1'] = df['year_1'].dt.year
    data_filtered = df[(df['year_1'] >= 1980) & (df['year_1'] <= 2022)]
    fig = px.choropleth(data_filtered,
                        locations="country",
                        locationmode="country names",
                        color="co2_per_capita",
                        hover_name="country",
                        hover_data={"year": True, "co2_per_capita": True},
                        animation_frame="year_1",
                        color_continuous_scale=px.colors.sequential.Viridis,
                        projection="miller",
                        title="Per Capita CO2 Emissions (1980-2022)",
                        height=600, 
                        width=1000)
    fig.update_layout(coloraxis_colorbar={'title': 'CO2 per capita (tons)', 'ticks': 'outside', 'tickvals': [0, 10, 20, 30, 40, 50, 60]},
                      geo=dict(showframe=False, showcoastlines=True, coastlinecolor="RebeccaPurple"),
                      margin={"r": 10, "t": 50, "l": 10, "b": 0})
    st.plotly_chart(fig)
    st.markdown("<br>", unsafe_allow_html=True)  # Add space after the third analysis

    # Histograms of Selected Columns
    st.markdown("### Histograms of Selected Columns")
    selected_columns = ['country', 'year', 'population', 'gdp', 'co2', 'co2_growth_prct', 'coal_co2', 
                        'consumption_co2', 'consumption_co2_per_gdp', 'land_use_change_co2']
    df = df[selected_columns]
    df[selected_columns].hist(figsize=(15, 12), bins=20, edgecolor='black', layout=(4, 3))
    plt.tight_layout()
    st.pyplot(plt)
    st.markdown("<br>", unsafe_allow_html=True)  # Add space after the fourth analysis

    # Line Plots of CO2 Emissions Over Time
    st.markdown("### CO2 Emissions Over Time")
    df.fillna(df.median(numeric_only=True), inplace=True)
    columns_to_plot = df.columns[4:]

    col1, col2 = st.columns(2)
    def is_numeric_series(series):
        return pd.api.types.is_numeric_dtype(series)

    for i, column in enumerate(columns_to_plot):
        if is_numeric_series(df[column]):
            plt.figure(figsize=(10, 6))
            sns.lineplot(data=df, x='year', y=column)
            plt.title(f'{column} vs Year')
            plt.ylabel(column)
            plt.xlabel('Year')
            plt.xlim(1980, 2022)
            plt.tight_layout()
            
            if i % 2 == 0:
                with col1:
                    st.pyplot(plt)
            else:
                with col2:
                    st.pyplot(plt)
            plt.close()
        else:
            st.write(f"Column '{column}' contains non-numeric data and will be skipped.")
    st.markdown("<br>", unsafe_allow_html=True)  # Add space after the fifth analysis

    # Correlation Heatmap
    st.markdown("### Correlation Heatmap")
    df_numeric = df.select_dtypes(include=[np.number])
    correlation_matrix = df_numeric.corr()

    plt.figure(figsize=(12, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
    plt.title('Correlation Heatmap', fontsize=16)
    plt.tight_layout()
    st.pyplot(plt)

    

    st.markdown("<br>", unsafe_allow_html=True)  # Add space after the third analysis

    # Histograms of Selected Columns
    st.markdown("### CO2 Emissions by World Region")
    
    # Correct the region names to match those in the dataset
    regions_of_interest_corrected = [
    'China', 'India', 'United States', 'European Union (27)',
    'Europe (excl. EU-27)', 'Asia (excl. China and India)',
    'Africa', 'South America', 'North America (excl. USA)', 'Oceania'
]

# Filter the data again using the corrected region names
    filtered_data_corrected = df[df['country'].str.lower().isin([region.lower() for region in regions_of_interest_corrected])]

# Aggregate the data
    pivot_data_corrected = filtered_data_corrected.pivot_table(index='year', columns='country', values='co2', aggfunc='sum').fillna(0)

# Plotting the stacked area chart
    plt.figure(figsize=(14, 8))
    pivot_data_corrected.plot(kind='area', stacked=True, cmap='tab20')

# Adding title and labels
    plt.title('Annual CO2 Emissions by World Region (Selected Regions)', fontsize=16)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('CO2 Emissions (Mt)', fontsize=12)
    plt.legend(title='Region', loc='upper left', bbox_to_anchor=(1.0, 1.0))

# Adjusting x-axis ticks to show every 5th year and rotating the labels
    plt.xticks(ticks=pivot_data_corrected.index[::5], rotation=45)

    plt.tight_layout()
    st.pyplot(plt)
    
    #############################################

    
# Linear Regression Tab
elif tab == "Linear Regression":
    st.markdown("<br>", unsafe_allow_html=True)
    df = pd.read_csv("model_data.csv", encoding="ISO-8859-1")

    st.markdown("## Linear Regression Analysis")

    # Define the features (X) and target (y)
    X = df[['gdp', 'coal_co2', 'land_use_change_co2', 'consumption_co2', 'consumption_co2_per_gdp']]
    y = df['co2']

    # Split data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create and train the model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Create a DataFrame for plotting
    results = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})

    # Plot the results
    #st.markdown("### Actual vs. Predicted CO2 Emissions")
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Actual', y='Predicted', data=results, alpha=0.6)
    plt.plot([results['Actual'].min(), results['Actual'].max()], [results['Actual'].min(), results['Actual'].max()], 'r--', lw=2)  # Diagonal line
    plt.xlabel('Actual CO2 Emissions')
    plt.ylabel('Predicted CO2 Emissions')
    plt.xlabel('Actual CO2 Emissions (Mt)')
    plt.ylabel('Predicted CO2 Emissions (Mt)')
    plt.title('Actual vs. Predicted CO2 Emissions')
    st.pyplot(plt)

    # Display the results DataFrame
    st.markdown("### Prediction Results")
    st.dataframe(results)

    # Evaluate the model
    mse_lin = mean_squared_error(y_test, y_pred)
    r2_lin = r2_score(y_test, y_pred)

    # Print model summary
    st.markdown("### Linear Regression Model Summary")
    st.write(f"**Coefficients:** {model.coef_}")
    st.write(f"**Intercept:** {model.intercept_}")
    st.write(f"**Mean Squared Error:** {mse_lin}")
    st.write(f"**R-squared:** {r2_lin}")
    
    





# Random Forest Tab
if tab == "Random Forest":
    st.markdown("<br>", unsafe_allow_html=True)
    df = pd.read_csv("model_data.csv", encoding="ISO-8859-1")
    st.markdown("## Random Forest Analysis")

    # Define the features (X) and target (y)
    X = df[['gdp', 'coal_co2', 'land_use_change_co2', 'consumption_co2', 'consumption_co2_per_gdp']]
    y = df['co2']

    # Split data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create and train the Random Forest Regressor
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Create a DataFrame for plotting
    results = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})

    # Plot the results
    #st.markdown("### Actual vs. Predicted CO2 Emissions (Random Forest)")
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Actual', y='Predicted', data=results, alpha=0.6)
    plt.plot([results['Actual'].min(), results['Actual'].max()], [results['Actual'].min(), results['Actual'].max()], 'r--', lw=2)  # Diagonal line
    plt.xlabel('Actual CO2 Emissions')
    plt.ylabel('Predicted CO2 Emissions')
    plt.xlabel('Actual CO2 Emissions (Mt)')
    plt.ylabel('Predicted CO2 Emissions (Mt)')
    plt.title('Actual vs. Predicted CO2 Emissions (Random Forest)')
    st.pyplot(plt)

    # Display the results DataFrame
    st.markdown("### Prediction Results")
    st.dataframe(results)

    # Evaluate the model
    mse_rf = mean_squared_error(y_test, y_pred)
    r2_rf = r2_score(y_test, y_pred)

    # Print model summary
    st.markdown("### Random Forest Regressor Model Summary")
    st.write(f"**Number of Trees:** {model.n_estimators}")
    st.write(f"**Feature Importances:** {model.feature_importances_}")
    st.write(f"**Mean Squared Error:** {mse_rf}")
    st.write(f"**R-squared:** {r2_rf}")
    
    
# Gradient Boosting Tab
elif tab == "Gradient Boosting":
    st.markdown("<br>", unsafe_allow_html=True)
    df = pd.read_csv("model_data.csv", encoding="ISO-8859-1")

    st.markdown("## Gradient Boosting Regressor Analysis")

    # Define the features (X) and target (y)
    X = df[['gdp', 'coal_co2', 'land_use_change_co2', 'consumption_co2', 'consumption_co2_per_gdp']]
    y = df['co2']

    # Split data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create and train the Gradient Boosting Regressor
    model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Create a DataFrame for plotting
    results = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})

    # Plot the results
    #st.markdown("### Actual vs. Predicted CO2 Emissions (Gradient Boosting)")
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Actual', y='Predicted', data=results, alpha=0.6)
    plt.plot([results['Actual'].min(), results['Actual'].max()], [results['Actual'].min(), results['Actual'].max()], 'r--', lw=2)  # Diagonal line
    plt.xlabel('Actual CO2 Emissions')
    plt.ylabel('Predicted CO2 Emissions')
    plt.xlabel('Actual CO2 Emissions (Mt)')
    plt.ylabel('Predicted CO2 Emissions (Mt)')
    plt.title('Actual vs. Predicted CO2 Emissions (Gradient Boosting)')
    st.pyplot(plt)

    # Display the results DataFrame
    st.markdown("### Prediction Results")
    st.dataframe(results)

    # Evaluate the model
    mse_gb = mean_squared_error(y_test, y_pred)
    r2_gb = r2_score(y_test, y_pred)

    # Print model summary
    st.markdown("### Gradient Boosting Regressor Model Summary")
    st.write(f"**Number of Estimators:** {model.n_estimators}")
    st.write(f"**Learning Rate:** {model.learning_rate}")
    st.write(f"**Mean Squared Error:** {mse_gb}")
    st.write(f"**R-squared:** {r2_gb}")
    
    
    
elif tab == "Overview":
    st.markdown("<br>", unsafe_allow_html=True)
    df = pd.read_csv("model_data.csv", encoding="ISO-8859-1")

    st.subheader("Overview of Products")

    # Create and display the DataFrame
    st.dataframe(df)
    
    

