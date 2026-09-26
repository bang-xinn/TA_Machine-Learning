import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
    export_text
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================================
# Membuat folder model jika belum ada
# ==========================================================
os.makedirs("model", exist_ok=True)

# ==========================================================
# Membaca dataset
# ==========================================================
df = pd.read_csv("dataset/rekomendasi.csv")

print("=" * 60)
print("Jumlah Dataset :", len(df))
print("=" * 60)

# ==========================================================
# Menentukan fitur dan target
# ==========================================================
X = df[["Rating", "Label"]].copy()
y = df["Rekomendasi"]

# ==========================================================
# Encoding fitur Label
# ==========================================================
encoder_label = LabelEncoder()

X["Label"] = encoder_label.fit_transform(X["Label"])

print("\nEncoding Label Sentimen")

for i, kelas in enumerate(encoder_label.classes_):
    print(f"{kelas} -> {i}")

# ==========================================================
# Encoding target
# ==========================================================
encoder_target = LabelEncoder()

y = encoder_target.fit_transform(y)

print("\nEncoding Target")

for i, kelas in enumerate(encoder_target.classes_):
    print(f"{kelas} -> {i}")

# ==========================================================
# Split Data
# ==========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nData Train :", len(X_train))
print("Data Test  :", len(X_test))

# ==========================================================
# Membuat Model Decision Tree
# ==========================================================
model = DecisionTreeClassifier(
    criterion="entropy",
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================================
# Prediksi
# ==========================================================
y_pred = model.predict(X_test)

# ==========================================================
# Evaluasi
# ==========================================================
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\n================ HASIL EVALUASI ================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\n============== CLASSIFICATION REPORT ==============\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=encoder_target.classes_,
        zero_division=0
    )
)

# ==========================================================
# Confusion Matrix
# ==========================================================
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=encoder_target.classes_
)

fig, ax = plt.subplots(figsize=(7, 6))

disp.plot(ax=ax, cmap="Blues", values_format="d")

plt.title("Confusion Matrix Decision Tree")

plt.tight_layout()

plt.savefig(
    "model/confusion_matrix_decision_tree.png",
    dpi=300
)

plt.close()

print("\nConfusion Matrix berhasil disimpan.")

# ==========================================================
# Visualisasi Decision Tree
# ==========================================================
plt.figure(figsize=(18, 10))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=encoder_target.classes_,
    filled=True,
    rounded=True,
    fontsize=10,
    precision=2
)

plt.title("Decision Tree")

plt.tight_layout()

plt.savefig(
    "model/decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Visualisasi Decision Tree berhasil disimpan.")

# ==========================================================
# Export Rules Decision Tree
# ==========================================================
rules = export_text(
    model,
    feature_names=list(X.columns)
)

with open(
    "model/decision_tree_rules.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(rules)

print("Rules Decision Tree berhasil disimpan.")

# ==========================================================
# Simpan Model
# ==========================================================
with open("model/decision_tree_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/label_encoder_sentimen.pkl", "wb") as f:
    pickle.dump(encoder_label, f)

with open("model/label_encoder_rekomendasi.pkl", "wb") as f:
    pickle.dump(encoder_target, f)

print("\nModel berhasil disimpan.")

# ==========================================================
# Informasi Pohon
# ==========================================================
print("\n=============== INFORMASI MODEL ===============")

print("Kedalaman Pohon :", model.get_depth())
print("Jumlah Node     :", model.tree_.node_count)

print("\n===============================================")
print("Decision Tree selesai dijalankan.")
print("===============================================")