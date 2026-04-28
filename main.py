import pandas as pd

df = pd.read_csv('Instagram data.csv', encoding='latin1')

df['total_interactions'] = df['Likes'] + df['Comments'] + df['Shares'] + df['Saves']
df['engagement_rate'] = df['total_interactions'] / df['Impressions']

threshold = df['engagement_rate'].quantile(0.75)
df['is_high_engagement'] = (df['engagement_rate'] > threshold).astype(int)

print(f"Data Loaded. High Engagement Threshold: {threshold:.2%}")