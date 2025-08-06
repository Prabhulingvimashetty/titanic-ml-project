# titanic_model.py

import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
titanic = sns.load_dataset('titanic')
print("Data loaded successfully!")

# Drop columns that are not useful
titanic = titanic.drop(['deck', 'embark_town', 'alive', 'class', 'who', 'adult_male'], axis=1)

# Handle missing values
titanic['age'].fillna(titanic['age'].median(), inplace=True)
titanic['embarked'].fillna(titanic['embarked'].mode()[0], inplace=True)

# Drop rows with remaining missing values
titanic.dropna(inplace=True)

# Encode categorical variables
label_encoders = {}
for column in titanic.select_dtypes(include=['object', 'category']):
    le = LabelEncoder()
    titanic[column] = le.fit_transform(titanic[column])
    label_encoders[column] = le

# Define features and target
X = titanic.drop('survived', axis=1)
y = titanic['survived']

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
