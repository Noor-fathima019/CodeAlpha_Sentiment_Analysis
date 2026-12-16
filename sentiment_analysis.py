import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from textblob import TextBlob

# Create output folder
os.makedirs("sentiment_output", exist_ok=True)

# Load dataset
df = pd.read_csv("customer_reviews.csv")

# Display dataset overview
print("\n========== SENTIMENT ANALYSIS ==========")

print("\nTotal Reviews:", len(df))

print("\nFirst Five Reviews:")
print(df.head())

# Calculate sentiment polarity
df["Polarity"] = df["Review"].apply(
    lambda review: TextBlob(str(review)).sentiment.polarity
)

# Classify sentiment
def classify_sentiment(score):
    if score > 0:
        return "Positive"
    elif score < 0:
        return "Negative"
    else:
        return "Neutral"

df["Sentiment"] = df["Polarity"].apply(classify_sentiment)

# Display sentiment results
print("\n========== SENTIMENT RESULTS ==========")
print(df[["Review", "Polarity", "Sentiment"]].to_string(index=False))

# Count sentiments
sentiment_counts = df["Sentiment"].value_counts()

print("\n========== SENTIMENT SUMMARY ==========")
print(sentiment_counts)

# Save results
df.to_csv("sentiment_output/sentiment_results.csv", index=False)

# 1. Sentiment Distribution Bar Chart
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Sentiment")
plt.title("Customer Review Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig("sentiment_output/sentiment_distribution.png")
plt.close()

# 2. Sentiment Pie Chart
plt.figure(figsize=(7, 7))
plt.pie(
    sentiment_counts,
    labels=sentiment_counts.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Customer Sentiment Percentage")
plt.tight_layout()
plt.savefig("sentiment_output/sentiment_percentage.png")
plt.close()

# 3. Polarity Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Polarity"], bins=10, kde=True)
plt.title("Review Sentiment Polarity Distribution")
plt.xlabel("Polarity Score")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("sentiment_output/polarity_distribution.png")
plt.close()

print("\nTASK 4 COMPLETED SUCCESSFULLY!")
print("Results and charts saved in sentiment_output folder.")