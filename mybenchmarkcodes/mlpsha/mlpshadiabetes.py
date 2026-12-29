import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


data = pd.read_csv('diabetes.csv')
y = data.pop('Outcome').values
x = data.values

X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=2
)


imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_test  = imputer.transform(X_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)


X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_test  = torch.tensor(y_test, dtype=torch.float32)


class MLPsha(nn.Module):
    def __init__(self, input_size=8, hidden_size=20):
        super().__init__()
        self.hidden = nn.Linear(input_size, hidden_size)
        self.relu   = nn.ReLU()
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.relu(self.hidden(x))
        return self.output(x).squeeze()


torch.manual_seed(42)
model = MLPsha(input_size=X_train.shape[1], hidden_size=20)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0118, weight_decay=0.08)


for epoch in range(200):
    logits = model(X_train)
    loss = criterion(logits, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1:3d} | Loss: {loss.item():.4f}")

with torch.no_grad():
    train_probs = torch.sigmoid(model(X_train))
    test_probs  = torch.sigmoid(model(X_test))

    train_preds = (train_probs >= 0.5).float()
    test_preds  = (test_probs >= 0.5).float()

    train_auc = roc_auc_score(y_train.numpy(), train_probs.numpy())
    test_auc  = roc_auc_score(y_test.numpy(), test_probs.numpy())

    print(f"\nTrain Accuracy: {(train_preds == y_train).float().mean():.4f} | Train ROC-AUC: {train_auc:.4f}")
    print(f"Test Accuracy:  {(test_preds == y_test).float().mean():.4f} | Test ROC-AUC:  {test_auc:.4f}")

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params}")
