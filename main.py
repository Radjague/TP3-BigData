import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ======================
# 2. Load Data
# ======================
print("Loading data...")
data = pd.read_csv('Sample - Superstore.csv', encoding='latin1')

print("\nFirst 5 rows:")
print(data.head())

# ======================
# 3. Data Cleaning
# ======================
print("\nCleaning data...")

# حذف القيم الناقصة
data.dropna(inplace=True)

# حذف التكرار
data.drop_duplicates(inplace=True)

# تحويل التاريخ
data['Order Date'] = pd.to_datetime(data['Order Date'])

print("Data cleaned successfully!")

# ======================
# 4. Basic Analysis (EDA)
# ======================
print("\nBasic statistics:")
print(data.describe())

# ======================
# 5. Sales Over Time
# ======================
print("\nPlotting sales over time...")

sales_trend = data.groupby('Order Date')['Sales'].sum()

plt.figure()
sales_trend.plot()
plt.title('Sales Over Time')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.grid()
plt.show()

# ======================
# 6. Top 10 Products
# ======================
print("\nTop 10 Products:")

top_products = data.groupby('Product Name')['Sales'].sum().nlargest(10)
print(top_products)

plt.figure()
top_products.plot(kind='bar')
plt.title('Top 10 Products by Sales')
plt.xlabel('Product')
plt.ylabel('Sales')
plt.xticks(rotation=45)
plt.show()

# ======================
# 7. Sales by Region
# ======================
print("\nSales by Region:")

region_sales = data.groupby('Region')['Sales'].sum()
print(region_sales)

plt.figure()
region_sales.plot(kind='bar')
plt.title('Sales by Region')
plt.xlabel('Region')
plt.ylabel('Sales')
plt.show()

# ======================
# 8. Clustering (Advanced)
# ======================
from sklearn.cluster import KMeans

print("\nApplying clustering...")

X = data[['Sales']]
model = KMeans(n_clusters=3, random_state=0)
data['Cluster'] = model.fit_predict(X)

print("Clustering added!")

# ======================
# 9. Save Cleaned Data
# ======================
print("\nSaving cleaned data...")

data.to_csv('cleaned_data.csv', index=False)

print("Saved as cleaned_data.csv")

# ======================
# 10. Final Message
# ======================
print("\nProject completed successfully!")