# Spam-Ham Classifier

This project implements a spam-ham classifier using a Naive Bayes model. The classifier is designed to categorize emails as either spam or ham based on their content.

## Project Structure

```
spam-ham-classifier/
├── data/
│   ├── spam_sample.csv        # Sample dataset for training and testing
├── models/
│   ├── nb_model.joblib        # Trained Naive Bayes model
│   ├── tfidf_vectorizer.joblib # TF-IDF vectorizer for text transformation
├── src/
│   ├── utils.py               # Utility functions for data processing and evaluation
│   ├── data_prep.py           # Data preparation script
│   ├── train_model.py          # Model training script
│   └── classify_by_email.py    # Email classification script
├── requirements.txt            # Project dependencies
└── README.md                   # Project documentation
```

## Getting Started

### Prerequisites

Make sure you have Python installed on your machine. You will also need to install the required packages listed in `requirements.txt`.

### Installation

1. Clone the repository:
   ```
   git clone <repository-url>
   cd spam-ham-classifier
   ```

2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

### Usage

1. Prepare the data:
   Run the `data_prep.py` script to load and preprocess the dataset.
   ```
   python src/data_prep.py
   ```

2. Train the model:
   Execute the `train_model.py` script to train the Naive Bayes model and save it along with the TF-IDF vectorizer.
   ```
   python src/train_model.py
   ```

3. Classify an email:
   Use the `classify_by_email.py` script to classify a new email as spam or ham.
   ```
   python src/classify_by_email.py --email "Your email content here"
   ```

## License

This project is licensed under the MIT License. See the LICENSE file for more details.