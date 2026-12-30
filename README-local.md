# Mental Health Text Classification Using MLOps

## 1. Project Overview

This project develops a machine learning system for classifying mental health-related text into seven categories using Natural Language Processing (NLP).

The project also demonstrates MLOps practices, including experiment tracking, data version control, model management, and application deployment.

## 2. Dataset

Dataset: Sentiment Analysis for Mental Health

The dataset contains seven categories:

- Anxiety
- Bipolar
- Depression
- Normal
- Personality disorder
- Stress
- Suicidal

## 3. Technologies Used

- Python
- Pandas and NumPy
- NLTK
- Scikit-learn
- TF-IDF
- Logistic Regression
- MLflow
- Git
- DVC
- Streamlit

## 4. Machine Learning Model

Three machine learning algorithms were evaluated:

- Logistic Regression
- Multinomial Naive Bayes
- Random Forest

Balanced Logistic Regression was selected as the final model.

Final performance:

- Accuracy: 76.45%
- Macro F1-score: 72.91%

## 5. MLOps Tools

- MLflow: Experiment tracking and model logging.
- Git: Source code version control.
- DVC: Dataset version control.
- Streamlit: Model deployment through a web application.

## 6. Project Structure

- Notebooks: Model experimentation, final pipeline, and MLflow.
- models: Saved machine learning model.
- Dataset folder: Dataset files and DVC tracking file.
- app.py: Streamlit deployment application.
- requirements.txt: Project dependencies.

## 7. How to Run the Project

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the Streamlit application

```bash
streamlit run app.py
```

### Step 3: Open the application

The application will open in your web browser.

Enter a text statement and click Predict Category to view the predicted category.

## 8. Important Note

This project is developed for educational and research purposes. Its predictions are not medical diagnoses.