import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set page config
st.set_page_config(page_title="Customer Segmentation & LTV Dashboard", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv('data/processed/abt.csv')

def main():
    st.title("Customer Segmentation and Lifetime Value Dashboard")
    
    # Load data
    try:
        df = load_data()
    except Exception as e:
        st.error(f"Error loading data: {e}. Please ensure data/processed/abt.csv exists.")
        return
        
    # Sidebar
    st.sidebar.header("Navigation & Filters")
    cluster_filter = st.sidebar.multiselect("Select Clusters to view:", options=df['Cluster'].unique(), default=df['Cluster'].unique())
    
    # Filter data
    filtered_df = df[df['Cluster'].isin(cluster_filter)]
    
    # Section 1: Overview
    st.header("Overview")
    st.write(f"Total Customers in view: {len(filtered_df)}")
    st.write("This dashboard provides insights into our customer base based on RFM analysis and K-Means clustering.")
    
    # Chart 1: Pie chart of clusters
    st.subheader("Customer Base Distribution by Segment")
    fig1, ax1 = plt.subplots(figsize=(6, 6))
    cluster_counts = filtered_df['Cluster'].value_counts()
    ax1.pie(cluster_counts, labels=[f"Cluster {i}" for i in cluster_counts.index], autopct='%1.1f%%', startangle=90)
    ax1.axis('equal')
    st.pyplot(fig1)
    
    # Section 2: Customer Segments
    st.header("Customer Segments")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Chart 2: Scatter plot of Income vs Monetary
        st.subheader("Income vs. Spend (Monetary) by Cluster")
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        sns.scatterplot(data=filtered_df, x='income', y='Monetary', hue='Cluster', palette='viridis', ax=ax2)
        ax2.set_title("Income vs Monetary")
        st.pyplot(fig2)
        
    with col2:
        # Chart 3: Box plot of Recency
        st.subheader("Distribution of Recency across Segments")
        fig3, ax3 = plt.subplots(figsize=(8, 6))
        sns.boxplot(data=filtered_df, x='Cluster', y='Recency', palette='viridis', ax=ax3)
        ax3.set_title("Recency Distribution")
        st.pyplot(fig3)
        
    # Chart 4: 3D Scatter plot of RFM
    st.subheader("3D Scatter Plot of RFM Variables")
    fig4 = plt.figure(figsize=(10, 8))
    ax4 = fig4.add_subplot(111, projection='3d')
    scatter = ax4.scatter(filtered_df['Recency'], filtered_df['Frequency'], filtered_df['Monetary'], 
                          c=filtered_df['Cluster'], cmap='viridis', marker='o')
    ax4.set_xlabel('Recency')
    ax4.set_ylabel('Frequency')
    ax4.set_zlabel('Monetary')
    legend1 = ax4.legend(*scatter.legend_elements(), title="Clusters")
    ax4.add_artist(legend1)
    st.pyplot(fig4)
    
    # Section 3: Value Prediction
    st.header("Value Prediction")
    st.write("Based on our Linear Regression model, we analyze feature importance for Lifetime Value prediction.")
    
    # Chart 5: Feature Importance Bar Chart (Recalculating briefly for demo purposes)
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    
    features = ['Recency', 'Frequency', 'Monetary', 'age', 'income']
    # Using the same proxy as in the notebook
    y = filtered_df['Monetary'] * 1.5 + (filtered_df['income'] * 0.01)
    X = filtered_df[features]
    
    if len(X) > 10: # Ensure enough data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = LinearRegression()
        model.fit(X_scaled, y)
        
        importance = pd.Series(model.coef_, index=features).sort_values()
        
        st.subheader("LTV Model Feature Importance")
        fig5, ax5 = plt.subplots(figsize=(8, 5))
        importance.plot(kind='barh', ax=ax5, color='teal')
        ax5.set_xlabel("Coefficient Value")
        ax5.set_title("Feature Importance")
        st.pyplot(fig5)
    else:
        st.write("Not enough data to run the regression model.")

if __name__ == "__main__":
    main()
