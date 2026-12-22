# K14 versioning demonstration
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    make_scorer,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)

# GET DATA
df = pd.read_excel("joined_content_sales.xlsx")
df.columns = df.columns.str.replace("\n", " ")
df.columns = df.columns.str.strip()

print(df.head())
print(df.columns)

# PREPARE FEATURES
df["total_income"] = df["Sales without Co-Pro"] + df["Co-Pro Sales"]
df["total_cost"] = (
    df["Distribution Costs  (exc. Amort & IPA & CBS)"]
    + df["IPA Costs"]
    + df["BEPA Costs"]
    + df["CBS Costs"]
).abs()
df["roi"] = (df["total_income"] > df["total_cost"]).astype(int)

for col in df.columns:
    if "Distribution" in col:
        print(repr(col))

print(df.head())

# BEGIN TRAINING
# X = features used by the model
# y = target = roi
model_df = df[[
    "Genre Production",
    "Content Type",
    "Tx Year Series",
    "Episode Count",
    "roi",
]].dropna()

model_df["Genre_Content_Interaction"] = (
    model_df["Genre Production"].astype(str)
    + "_"
    + model_df["Content Type"].astype(str)
)

X = model_df[["Genre Production", "Content Type", "Genre_Content_Interaction"]]
y = model_df["roi"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Logistic regression requires numbers, so use one-hot encoding.
# get_dummies creates a 1 or 0 column for each category.
X_train_encoded = pd.get_dummies(X_train)
X_test_encoded = pd.get_dummies(X_test)
X_train_encoded, X_test_encoded = X_train_encoded.align(
    X_test_encoded,
    join="left",
    axis=1,
    fill_value=0,
)

print(X_train_encoded.columns)
print(X_train.isna().sum())

# Compare different C values using cross-validation on training data only.
# Class 0 means income did not exceed costs.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
recall_unprofitable = make_scorer(recall_score, pos_label=0)

for c_value in [1.0, 0.5, 0.1]:
    candidate_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        C=c_value,
    )
    cv_scores = cross_val_score(
        candidate_model,
        X_train_encoded,
        y_train,
        cv=cv,
        scoring=recall_unprofitable,
    )
    print(f"C={c_value}")
    print("Recall scores:", cv_scores)
    print("Mean recall:", cv_scores.mean())
    print("Standard deviation:", cv_scores.std())
    print()

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    C=0.5,
)

# TRAIN THE MODEL
model.fit(X_train_encoded, y_train)
print("model trained")

print("\nModel coefficients")
coefficients = pd.DataFrame({
    "Feature": X_train_encoded.columns,
    "Coefficient": model.coef_[0],
})
print(coefficients.sort_values("Coefficient", ascending=False).to_string(index=False))

# PREDICT VS THE TEST SET
y_pred = model.predict(X_test_encoded)
print(y_pred)

print("accuracy")
print(accuracy_score(y_test, y_pred))

print("class balance")
print(y.value_counts(normalize=True))

print("classification report")
print(classification_report(y_test, y_pred))

print("confusion matrix")
print(confusion_matrix(y_test, y_pred))

print("looking for bias")
print(df["Genre Production"].value_counts(normalize=True))
