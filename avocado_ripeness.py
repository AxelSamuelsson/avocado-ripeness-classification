"""Classify Hass avocados into five ripeness stages from colour and day of storage."""

import glob
import os
import subprocess

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

FEATURES = ["L", "a", "b", "Day of Experiment"]
TARGET = "Ripening Index Classification"
RAW_DIR = "data/AvoPics"
CUT_DIR = "data/AvoCut"
LABEL_FILE = "data/Hassdata.xlsx"


def mean_lab_colour(path, n_pixels=650):
    """Return the mean L, a and b values of randomly sampled opaque pixels."""
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)  # blue, green, red, alpha
    ys, xs = np.where(image[:, :, 3] > 250)         # skip the removed background

    lab = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2LAB)
    idx = np.random.choice(len(ys), size=n_pixels, replace=False)
    pixels = lab[ys[idx], xs[idx]]

    # Convert from the OpenCV scale to the CIELAB scale
    L = pixels[:, 0] * (100.0 / 255.0)
    a = pixels[:, 1] - 128.0
    b = pixels[:, 2] - 128.0
    return L.mean(), a.mean(), b.mean()


def extract_features(folder):
    """Build a table with one row of colour features per image."""
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "*.png"))):
        name = os.path.splitext(os.path.basename(path))[0]
        rows.append((name, *mean_lab_colour(path)))
    return pd.DataFrame(rows, columns=["File Name", "L", "a", "b"])


# --- 1. Remove the image backgrounds ---
subprocess.run(["rembg", "p", RAW_DIR, CUT_DIR], check=True)


# --- 2. Extract colour features ---
labels = pd.read_excel(LABEL_FILE,
                       usecols=["File Name", "Day of Experiment", "Sample", TARGET])
data = extract_features(CUT_DIR).merge(labels, on="File Name", how="left",
                                   validate="one_to_one")
assert data[TARGET].notna().all(), "Some images have no label"

print(len(data))                   # images
print(data["Sample"].nunique())    # avocados
print(data[TARGET].value_counts()) # images per class


# --- 3. Split (grouped by avocado) and scale ---
splitter = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=42)
train_idx, test_idx = next(splitter.split(data, groups=data["Sample"]))
train, test = data.iloc[train_idx], data.iloc[test_idx]

# The scaler is fitted on the training data only
scaler = StandardScaler()
X_train = scaler.fit_transform(train[FEATURES])
X_test = scaler.transform(test[FEATURES])
y_train, y_test = train[TARGET], test[TARGET]


# --- 4. Tune and train the network ---
param_grid = {
    "hidden_layer_sizes": [(50,), (100,), (50, 25), (100, 50, 25), (150, 100, 50)],
    "alpha": [0.00001, 0.0001, 0.001, 0.01],  # L2 regularisation
    "learning_rate_init": [0.0001, 0.001, 0.01],
}

search = GridSearchCV(
    MLPClassifier(activation="relu", solver="adam", max_iter=1000, random_state=42),
    param_grid,
    cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
    scoring="accuracy",
    n_jobs=-1,
)
search.fit(X_train, y_train, groups=train["Sample"])
print(search.best_params_)

predictions = search.predict(X_test)


# --- 5. Evaluate on the validation set ---
sns.heatmap(confusion_matrix(y_test, predictions), annot=True, fmt="d", cmap="Blues",
            xticklabels=range(1, 6), yticklabels=range(1, 6))
plt.xlabel("Predicted stage")
plt.ylabel("Actual stage")
plt.title("MLP classifier confusion matrix")
plt.show()

print(accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))
