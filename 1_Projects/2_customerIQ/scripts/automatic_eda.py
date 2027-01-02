
import pandas as pd
from data_profiling import ProfileReport

# Load customer dataset
df = pd.read_csv(
    "data/raw/Telco-Customer-Churn.csv"
)

# Generate automated EDA
profile = ProfileReport(
    df,
    title="CustomerIQ - Automated EDA Report",
    explorative=True
)

# Export HTML report
profile.to_file(
    "reports/eda/customer_churn_eda.html"
)

print("Automatic EDA completed successfully!")
