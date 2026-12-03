
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler


# 1. LOAD DATA

data = pd.read_csv(
    r"D:\tops\python env\ML\data\OnlineRetail.csv",
    encoding='ISO-8859-1'
)

print('--- RAW DATA SHAPE ---')
print(data.shape)

print('\n--- MISSING VALUES BEFORE CLEANING ---')
print(data.isnull().sum())


# 2. DATA CLEANING

data = data.drop_duplicates()

data = data.dropna(subset=['CustomerID'])

data = data[
    ~data['InvoiceNo'].astype(str).str.startswith('C')
]

data = data[
    (data['Quantity'] > 0) &
    (data['UnitPrice'] > 0)
]

data['CustomerID'] = data['CustomerID'].astype(int)

data['InvoiceDate'] = pd.to_datetime(
    data['InvoiceDate'],
    format='mixed'
)

data['Sales'] = data['Quantity'] * data['UnitPrice']

print('\n--- CLEANED TRANSACTION DATA SHAPE ---')
print(data.shape)


# 3. CUSTOMER FEATURE ENGINEERING

customer_agg = data.groupby('CustomerID').agg(
    Total_Sales=('Sales', 'sum'),
    Sum_UnitPrice=('UnitPrice', 'sum')
)


# UNIQUE INVOICES

unique_invoices = (
    data[['CustomerID', 'InvoiceNo', 'InvoiceDate']]
    .drop_duplicates(subset=['CustomerID', 'InvoiceNo'])
    .sort_values(['CustomerID', 'InvoiceDate'])
)

unique_invoices['Order_Num'] = (
    unique_invoices.groupby('CustomerID').cumcount()
)


# FIRST AND SECOND ORDER

first_order = (
    unique_invoices[unique_invoices['Order_Num'] == 0]
    .set_index('CustomerID')['InvoiceDate']
)

second_order = (
    unique_invoices[unique_invoices['Order_Num'] == 1]
    .set_index('CustomerID')['InvoiceDate']
)


# REORDER TIME IN DAYS

customer_agg['Reorder_Time_Days'] = (
    second_order - first_order
).dt.total_seconds() / (24 * 3600)


# KEEP REPEAT CUSTOMERS

df = customer_agg.dropna().copy()

print('\n--- CUSTOMER DATA SHAPE ---')
print(df.shape)


# 4. OUTLIER TREATMENT

for col in ['Total_Sales', 'Sum_UnitPrice']:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    upper_limit = Q3 + 3 * IQR

    df[col] = np.where(
        df[col] > upper_limit,
        upper_limit,
        df[col]
    )


# 5. FEATURE SUMMARY

print('\n--- CUSTOMER FEATURE SUMMARY STATISTICS ---')
print(df.describe().round(2))


# 6. HISTOGRAM

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

for idx, col in enumerate(df.columns):

    sns.histplot(
        df[col],
        kde=True,
        ax=axes[idx],
        bins=30,
        color='steelblue'
    )

    axes[idx].set_title(f'Distribution of {col}')

plt.tight_layout()
plt.show()


# 7. CORRELATION HEATMAP

plt.figure(figsize=(6, 4))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    vmin=-1,
    vmax=1
)

plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.show()


# 8. STANDARD SCALING

scaler = StandardScaler()

scaled_data = scaler.fit_transform(df)

df_scaled = pd.DataFrame(
    scaled_data,
    columns=df.columns,
    index=df.index
)


# 9. BOXPLOT

plt.figure(figsize=(10, 5))

plt.boxplot(
    df_scaled.values,
    tick_labels=df_scaled.columns,
    patch_artist=True
)

plt.title('Boxplot of Standardized Customer Features')
plt.ylabel('Standardized Values (Z-score)')

plt.grid(
    axis='y',
    linestyle='--',
    alpha=0.5
)

plt.tight_layout()
plt.show()


# 10. ELBOW METHOD

inertia = []

k_values = range(1, 11)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(df_scaled)

    inertia.append(kmeans.inertia_)


plt.figure(figsize=(8, 5))

plt.plot(
    k_values,
    inertia,
    marker='o',
    linestyle='--'
)

plt.title('Elbow Method for Optimal k')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')

plt.grid(True, alpha=0.3)

plt.show()


# 11. K-MEANS CLUSTERING

model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df['kmean_ans'] = model.fit_predict(df_scaled)


print('\n================ K-MEANS MODEL ================')

print('Model Parameters:', model)

print('Inertia:', round(model.inertia_, 2))

print(
    'Silhouette Score:',
    round(silhouette_score(df_scaled, df['kmean_ans']), 3)
)

print(
    'Davies-Bouldin Score:',
    round(davies_bouldin_score(df_scaled, df['kmean_ans']), 3)
)

print('\nCluster Counts:\n')
print(df['kmean_ans'].value_counts())

print('\nCluster Averages (Original Scale):\n')
print(
    df.groupby('kmean_ans')
    [['Total_Sales', 'Sum_UnitPrice', 'Reorder_Time_Days']]
    .mean()
    .round(2)
)


# 12. CLUSTER VISUALIZATION

plt.figure(figsize=(9, 6))

sns.scatterplot(
    x=df['Total_Sales'],
    y=df['Reorder_Time_Days'],
    hue=df['kmean_ans'],
    palette='viridis'
)

plt.title('K-Means Customer Segmentation (k=4)')
plt.xlabel('Total Sales')
plt.ylabel('Reorder Time Days')

plt.show()


# 13. FINAL DATAFRAME

print('\n--- FINAL DATAFRAME PREVIEW ---')

print(df.head(10))

print('\nFinal Dataset Shape:', df.shape)


# 14. SAVE RESULT

df.to_csv(
    r"D:\tops\python env\ML\Unsupervised\customer_segmentation_results.csv"
)

print('\nCustomer Segmentation Project Completed!')
