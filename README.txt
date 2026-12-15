PHISHING EMAIL DETECTION MODEL - HOW TO RUN

Requirements: Python 3 and internet access for the first-time package installation.

1. Open this folder in VS Code.
2. In the terminal, create a virtual environment:
   python3 -m venv .venv
3. Activate it:
   source .venv/bin/activate
4. Install packages:
   pip install -r requirements.txt
5. Run:
   python phishing_detector.py
6. Read the evaluation output, then paste a sample email and press Enter on an empty line.

Project method:
- Dataset: emails.csv (small example dataset with phishing and safe labels).
- TF-IDF: converts email words into numerical features.
- Logistic Regression: learns to classify the examples.
- Evaluation: accuracy, confusion matrix, and classification report.

Important:
This is a beginner demonstration using a small sample dataset, not a production email filter.
Its accuracy on real-world emails may be poor. For a serious project, use a larger,
properly labelled dataset and test it on unseen real examples. Never rely on this model
alone to decide whether an email is safe.
