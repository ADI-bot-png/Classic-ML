import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load data & replace impossible 0s with NaN
df = pd.read_csv("heart_disease_uci.csv")
df[["trestbps", "chol"]] = df[["trestbps", "chol"]].replace(0, np.nan)

# 2. Target (0 = Healthy, 1 = Heart Disease) & feature split
y = (df["num"] > 0).astype(int).values
x = df.drop(columns=["id", "dataset", "origin", "num"], errors="ignore")

X_train, X_test, y_train, y_test = train_test_split(
    x, y, stratify=y, test_size=0.25, random_state=42
)

# 3. Preprocessing pipeline (dense output for PyTorch)
num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
cat_pipe = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
)

preprocessor = make_column_transformer(
    (num_pipe, make_column_selector(dtype_include="number")),
    (cat_pipe, make_column_selector(dtype_exclude="number")),
)

X_train = preprocessor.fit_transform(X_train)
X_test  = preprocessor.transform(X_test)

# 4. Convert to PyTorch float32 tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_test  = torch.tensor(y_test, dtype=torch.float32)

# 5. Define MLPsha (1 hidden layer)
class MLPsha(nn.Module):
    def __init__(self, input_size, hidden_size=20):
        super().__init__()
        self.hidden = nn.Linear(input_size, hidden_size)
        self.relu   = nn.ReLU()
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.relu(self.hidden(x))
        return self.output(x).squeeze()

# 6. Initialize model, loss function, and optimizer
torch.manual_seed(42)
model = MLPsha(input_size=X_train.shape[1], hidden_size=17)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.018, weight_decay=0.081)

# 7. Train the model
for epoch in range(200):
    logits = model(X_train)
    loss = criterion(logits, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1:3d} | Loss: {loss.item():.4f}")

# 8. Evaluate accuracy & parameter count
with torch.no_grad():
    train_preds = (torch.sigmoid(model(X_train)) >= 0.5).float()
    test_preds  = (torch.sigmoid(model(X_test)) >= 0.5).float()

    print(f"\nTrain Accuracy: {(train_preds == y_train).float().mean():.4f}")
    print(f"Test Accuracy:  {(test_preds == y_test).float().mean():.4f}")

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params}")
