import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_data():
    np.random.seed(42)
    
    # 1. Demographics
    num_customers = 1000
    customer_ids = np.arange(1, num_customers + 1)
    ages = np.random.randint(18, 71, size=num_customers)
    incomes = np.random.randint(30000, 150001, size=num_customers)
    
    # Add missing values in income (5%)
    missing_income_idx = np.random.choice(num_customers, size=int(0.05 * num_customers), replace=False)
    incomes = incomes.astype(float)
    incomes[missing_income_idx] = np.nan
    
    # Signup dates within the last 5 years
    end_date = datetime.now()
    start_date = end_date - timedelta(days=5*365)
    signup_dates = [start_date + timedelta(days=np.random.randint(0, 5*365)) for _ in range(num_customers)]
    
    demographics_df = pd.DataFrame({
        'customer_id': customer_ids,
        'age': ages,
        'income': incomes,
        'signup_date': signup_dates
    })
    
    # 2. Transactions
    num_transactions = 5000
    transaction_ids = np.arange(1, num_transactions + 1)
    t_customer_ids = np.random.choice(customer_ids, size=num_transactions)
    
    # Transaction dates within the last 2 years
    t_start_date = end_date - timedelta(days=2*365)
    transaction_dates = [t_start_date + timedelta(days=np.random.randint(0, 2*365)) for _ in range(num_transactions)]
    
    # Amounts: skewed distribution
    amounts = np.random.exponential(scale=50, size=num_transactions) + 10 # Base amount
    # Add outliers (massive spikes)
    outlier_idx = np.random.choice(num_transactions, size=int(0.01 * num_transactions), replace=False)
    amounts[outlier_idx] = amounts[outlier_idx] * 100 + 500
    
    categories = np.random.choice(['Electronics', 'Clothing', 'Home'], size=num_transactions, p=[0.2, 0.5, 0.3])
    
    transactions_df = pd.DataFrame({
        'transaction_id': transaction_ids,
        'customer_id': t_customer_ids,
        'transaction_date': transaction_dates,
        'amount': amounts,
        'category': categories
    })
    
    # Save to data/raw/
    os.makedirs('data/raw', exist_ok=True)
    demographics_df.to_csv('data/raw/demographics.csv', index=False)
    transactions_df.to_csv('data/raw/transactions.csv', index=False)

if __name__ == "__main__":
    generate_data()
