import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def main():
    # Load the example dataset stored in this same folder.
    data = pd.read_csv("emails.csv")
    X = data["text"].astype(str)
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # TF-IDF converts words into numerical features; Logistic Regression learns
    # patterns associated with phishing and safe examples.
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("\nMODEL EVALUATION")
    print("----------------")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}")
    print("\nConfusion matrix (labels: phishing, safe):")
    print(confusion_matrix(y_test, predictions, labels=["phishing", "safe"]))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    print("\nTRY YOUR OWN EMAIL")
    print("Paste the email text below. Press Enter on an empty line when finished.")
    lines = []
    while True:
        line = input()
        if not line:
            break
        lines.append(line)
    email = " ".join(lines)
    if email.strip():
        result = model.predict([email])[0]
        probabilities = model.predict_proba([email])[0]
        confidence = max(probabilities) * 100
        print(f"\nPrediction: {result.upper()}")
        print(f"Model confidence: {confidence:.1f}%")
        print("Reminder: This is a learning demo. Verify suspicious messages through the")
        print("official website or phone number; do not click links or share passwords/OTPs.")
    else:
        print("No email text entered.")

if __name__ == "__main__":
    main()
