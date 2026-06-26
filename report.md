# Executive Summary
The objective of this project is to build a comprehensive customer segmentation and predictive modeling pipeline to transition from generic marketing to targeted, data-driven personalization strategies. The dataset comprises 1000 synthetic customers with demographic information (age, income) and 5000 transaction records containing purchase amounts and categories.

# Methodology Review
1. **Data Cleaning**: The dataset contained intentionally injected noise. Missing values in the `income` column were imputed using the median income of the dataset to provide a statistically sound baseline without dropping valuable customer records. Extreme outliers in transaction `amount` were capped using the Interquartile Range (IQR) method to prevent massive spikes from skewing the clustering centroids.
2. **Feature Engineering (RFM)**: Raw transaction logs were transformed into a flattened customer profile representing their behavior. We calculated:
   - **Recency**: Days since the customer's last purchase relative to the maximum date in the dataset.
   - **Frequency**: Total count of distinct transactions per customer.
   - **Monetary**: Total spend across all transactions per customer.
3. **Clustering Approach**: Prior to clustering, features were standardized using `StandardScaler` to ensure features with large scales (like income) did not dominate the distance calculations. K-Means clustering was applied. We evaluated $K$ values from 2 to 10 using the Elbow Method (WCSS) and Silhouette Score, ultimately selecting $K=4$ as the optimal number of clusters that balances statistical cohesion with practical business marketability.
4. **Predictive Modeling**: A proxy for Customer Lifetime Value (LTV) was calculated, and a Linear Regression model was trained using a 75/25 Train-Test split. Feature importance was extracted from the model's coefficients.
5. **Statistical Validation**: A one-way ANOVA test was performed on the `Monetary` value across the identified clusters to prove that the differences in spending habits are mathematically significant and not random noise.

# Cluster Profiles
Based on the K-Means algorithm, our customer base naturally divides into the following personas:
* **Cluster 0 ("Average Earners, Low Spenders")**: Customers with moderate incomes who have purchased recently but have low overall monetary value and frequency. 
* **Cluster 1 ("High-Value Loyalists")**: Highly frequent purchasers with high overall monetary value. They are the core engine of revenue.
* **Cluster 2 ("Young & At-Risk")**: Younger demographic with low frequency and low monetary value, and a high recency score indicating they haven't purchased in a while.
* **Cluster 3 ("Wealthy Spenders")**: High-income individuals who spend significantly when they do buy, even if frequency is moderate.

# Actionable Recommendations
1. **Targeting Cluster 1 ("High-Value Loyalists")**: Implement a VIP loyalty program. Offer early access to new product lines and exclusive "members-only" discounts to reward their high frequency and monetary value, ensuring long-term retention.
2. **Re-engaging Cluster 2 ("Young & At-Risk")**: Since these customers have not purchased recently and have low frequency, launch an aggressive win-back email or SMS campaign. Offer a time-limited high-percentage discount (e.g., 20% off) on trendy items to re-stimulate their engagement before they churn completely.
3. **Upselling Cluster 3 ("Wealthy Spenders")**: This high-income group has proven they are willing to spend large amounts. Implement personalized recommendations for premium, high-margin products. Assign dedicated account managers or concierge shopping services to facilitate larger basket sizes during their infrequent visits.
