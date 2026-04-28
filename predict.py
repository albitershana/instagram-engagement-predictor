import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from textblob import TextBlob

plt.style.use('ggplot')

# --- DATA LOADING & TARGET ---
df = pd.read_csv('Instagram data.csv', encoding='latin1')
df['total_interactions'] = df['Likes'] + df['Comments'] + df['Shares'] + df['Saves']
df['engagement_rate'] = df['total_interactions'] / df['Impressions']
threshold = df['engagement_rate'].quantile(0.75)
df['is_high_engagement'] = (df['engagement_rate'] > threshold).astype(int)

# --- FEATURE ENGINEERING ---
df['caption_len'] = df['Caption'].str.len().fillna(0)
df['hashtag_count'] = df['Hashtags'].apply(lambda x: str(x).count('#'))
df['sentiment'] = df['Caption'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)

keywords = ['python', 'data', 'machinelearning', 'ai', 'projects']
for word in keywords:
    df[f'has_{word}'] = df['Caption'].str.contains(word, case=False).fillna(0).astype(int)

feature_cols = ['caption_len', 'hashtag_count', 'sentiment'] + [f'has_{word}' for word in keywords]
X = df[feature_cols]
y = df['is_high_engagement']

# --- MODEL TRAINING ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print(f"Model trained with {accuracy_score(y_test, model.predict(X_test)):.2f} accuracy.\n")

# --- INTERACTIVE USER INPUT ---
print("================================")
print("   IG POST SUCCESS PREDICTOR    ")
print("================================")

input_caption = input("Enter your post caption: ")
input_hashtags = input("Paste your hashtags (e.g. #data #python): ")

# Auto-calculate features from your input
c_len = len(input_caption)
h_count = input_hashtags.count('#')
sent = TextBlob(input_caption).sentiment.polarity
kw_flags = [int(word in input_caption.lower()) for word in keywords]

# Prepare data for model
user_data = [[c_len, h_count, sent] + kw_flags]
user_df = pd.DataFrame(user_data, columns=feature_cols)

# Make prediction
prediction = model.predict(user_df)
probability = model.predict_proba(user_df)[0][1]

print("\n--- RESULTS ---")
if prediction[0] == 1:
    print(f"Result: 🔥 HIGH ENGAGEMENT PREDICTED")
else:
    print(f"Result: ❄️ LOW ENGAGEMENT PREDICTED")

print(f"Confidence: {probability:.2%}")
print(f"Detected: {c_len} chars, {h_count} hashtags, {sent:.2f} sentiment score.")