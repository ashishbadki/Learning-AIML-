#inspecting the dataset

from turtle import shape

import pandas as pd

#Load the dataset

data = pd.read_csv('data/raw/Telco-Customer-Churn.csv')

#1. Dataset Overview
#- Dataset name and source.
print("Dataset Name: Telco Customer Churn")
print("Source: Official Telco Customer Churn dataset from Kaggle")
#- Number of rows and columns.
print(f"Number of rows: {len(data)}")
print(f"Number of columns: {len(data.columns)}")
#- Dataset dimensions.
print(f"Dataset dimensions: {data.shape}")
#- File format and size.
print(f"File format: CSV")
print(f"File size: {data.memory_usage(deep=True).sum() / (1024 * 1024):.2f} MB")
#- What does each row represent?
print("Each row represents a unique customer's information and their likelihood of churning.")

#2. Column / Feature Inspection
#- All column names.
print(f"All columns names: {data.columns.tolist()}")
#- Numerical and categorical columns.
print(f"Numerical columns: {data.select_dtypes(include=['int64', 'float64']).columns.tolist()}")
print(f"Categorical columns: {data.select_dtypes(include=['object']).columns.tolist()}")
#- Unique columns.
print(f"Unique columns: {data.nunique()}")
#- Constant columns.
print(f"Constant columns: {data.columns[data.nunique() == 1].tolist()}")
#- Potential identifiers.
print(f"Potential identifiers: {data.columns[data.nunique() == len(data)].tolist()}")
#- Target variable.
print(f"Target variable: Churn")

#3. Data Type Inspection
#   - Object/String.
print(f"Object/String columns: {data.select_dtypes(include=['object']).columns.tolist()}")
#   - Boolean.
print(f"Boolean columns: {data.select_dtypes(include=['bool']).columns.tolist()}")
#   - Datetime.
print(f"Datetime columns: {data.select_dtypes(include=['datetime64']).columns.tolist()}")

#4. Sample Record Inspection
#- First five records.
print(f"First five records:\n{data.head()}")
#- Last five records.
print(f"Last five records:\n{data.tail()}")
#- Random samples.
print(f"Random samples:\n{data.sample(n=5)}")
#- Representative records.
print(f"Representative records:\n{data.groupby('Churn').first()}")
#- Unexpected values.
print(f"Unexpected values:\n{data.isnull().sum()}")

#5. Missing Value Analysis
#- Missing value count.
print(f"Missing value count:\n{data.isnull().sum()}")
#- Missing percentage.
print(f"Missing percentage:\n{data.isnull().sum() / len(data) * 100}")
#- Missingness by column.
print(f"Missingness by column:\n{data.isnull().sum()}")
#- Missingness patterns.
print(f"Missingness patterns:\n{data.isnull().groupby(data.columns, axis=1).sum()}")
#- Possible reasons for missingness.
print("Possible reasons for missingness:")
print("- Incomplete data entry.")
print("- Data not applicable to certain customers.")
print("- Data collection issues.")

#6. Duplicate Analysis
#- Exact duplicate rows.
print(f"Exact duplicate rows: {data.duplicated().sum()}")
#- Duplicate IDs.
print(f"Duplicate IDs: {data[data.duplicated(keep=False)].shape[0]}")
#- Duplicate entities.
print(f"Duplicate entities: {data[data.duplicated(subset=['customerID'], keep=False)].shape[0]}")
#- Duplicate records across time.
print(f"Duplicate records across time: {data[data.duplicated(subset=['customerID', 'tenure'], keep=False)].shape[0]}")

#7. Statistical Analysis
#- Mean and median.
print(f"Mean and median:\n{data.describe().loc[['mean', '50%']]}")
#- Standard deviation.
print(f"Standard deviation:\n{data.describe().loc[['std']]}")
#- Minimum and maximum.
print(f"Minimum and maximum:\n{data.describe().loc[['min', 'max']]}")
#- Quartiles.
print(f"Quartiles:\n{data.describe().loc[['25%', '75%']]}")
#- Variance.
print(f"Variance:\n{data.var()}")
#- Skewness.
print(f"Skewness:\n{data.skew()}")
#- Distribution.
print(f"Distribution:\n{data.hist(bins=10)}")

#8. Categorical Analysis
#   - Unique categories.
print(f"Unique categories:\n{data.nunique()}")
#   - Category frequency.
print(f"Category frequency:\n{data.groupby('Churn').size()}")
#   - Rare categories.
print(f"Rare categories:\n{data.groupby('Churn').filter(lambda x: len(x) < 5)}")
#   - Inconsistent spelling.
print(f"Inconsistent spelling:\n{data['Churn'].str.strip().str.lower().value_counts()}")
#   - Unexpected category values.
print(f"Unexpected category values:\n{data['Churn'].isin(['Yes', 'No']).sum()}")

#9. Outlier Investigation
#- IQR method.
print(f"IQR method:\n{data.describe().loc[['25%', '75%']]}")
#- Z-score.
print(f"Z-score:\n{data.describe().loc[['mean', 'std']]}")
#- Distribution plots.
print(f"Distribution plots:\n{data.hist(bins=10)}")
#- Extreme values.
print(f"Extreme values:\n{data[(data < data.quantile(0.25)) | (data > data.quantile(0.75))].sum()}")
#- Domain-based validity.
print(f"Domain-based validity:\n{data[data['Churn'].isin(['Yes', 'No'])].shape[0]}")

#10. Relationship Analysis
#- Correlation.
print(f"Correlation:\n{data.corr()}")
#    - Covariance.
print(f"Covariance:\n{data.cov()}")
#    - Feature-target relationship.
print(f"Feature-target relationship:\n{data.corr()['Churn'].drop('Churn')}")
#    - Multicollinearity.
print(f"Multicollinearity:\n{data.corr()}")
#    - Interaction between features.
print(f"Interaction between features:\n{data.groupby('Churn').mean()}")

#11. Data Quality and Leakage
#- Invalid values.
print(f"Invalid values:\n{data.isnull().sum()}")
#    - Inconsistent records.
print(f"Inconsistent records:\n{data[data.duplicated(keep=False)].shape[0]}")
#    - Impossible values.
print(f"Impossible values:\n{data[data['Churn'].isin(['Yes', 'No']) == False].shape[0]}")
#    - Target leakage.
print(f"Target leakage:\n{data[data['Churn'].isin(['Yes', 'No'])].shape[0]}")
#    - Data collection issues.
print(f"Data collection issues:\n{data[data.isnull().any(axis=1)].shape[0]}")
#    - Temporal leakage.
print(f"Temporal leakage:\n{data[data['Churn'].isnull()].shape[0]}")

