import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

import pandas as pd

from matplotlib import pyplot as plt

import numpy as np

df = pd.read_csv("data/intercepts.csv")
print(df.head())

X_df = df.drop(columns = ["ticks", "y_arrive"]) #the training data dataframe is the og minus the answers column(s)
y_series = df[["y_arrive"]] #and vice versa

#sorting data out of the df
X_tensor = torch.tensor(X_df.values, dtype=torch.float32)
X_mean = X_tensor.mean(dim=0)
X_std = X_tensor.std(dim=0)
X_tensor = (X_tensor - X_tensor.mean(dim=0))/ (X_tensor.std(dim=0) + 1e-8)

y_tensor = torch.tensor(y_series.values, dtype=torch.float32)
y_tensor = y_tensor / 600

batch_size=32

dataset = TensorDataset(X_tensor, y_tensor)

train_size=int(0.8*len(dataset))
val_size=int(0.1*len(dataset))
test_size= len(dataset) - train_size - val_size

train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])

train_dataloader=DataLoader(train_ds, batch_size=batch_size, shuffle=True)
val_dataloader=DataLoader(val_ds, batch_size=batch_size, shuffle=False)
test_dataloader=DataLoader(test_ds, batch_size=batch_size, shuffle=False)

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.model_layers = nn.Sequential(
            nn.Linear(X_tensor.shape[1], 32),
            nn.ReLU(),
            nn.Linear(32, 15),
            nn.ReLU(),
            nn.Linear(15, y_tensor.shape[1])
        )

    def forward(self, x):
        output = self.model_layers(x)
        return output

model = NeuralNetwork()

loss_function = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

def train(dataloader, model, loss_function, optimizer):
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        pred = model(X)
        loss = loss_function(pred, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

def test(dataloader, model, loss_function, optimizer):
    model.eval()
    total_err = 0                     # was total_correct
    total_loss = 0
    num_samples = len(dataloader.dataset)
    num_batches = len(dataloader)
    with torch.no_grad():
        for batch_inputs, batch_truth in dataloader:
            predictions = model(batch_inputs)
            total_loss += loss_function(predictions, batch_truth).item()
            total_err += (predictions - batch_truth).abs().sum().item() * 600   # was the argmax line
    overall_loss = total_loss / num_batches
    overall_err = total_err / num_samples   # was overall_acc

    return overall_loss, overall_err

epochs = 20
training_loss_history = []
training_acc_history = []
val_loss_history = []
val_acc_history = []

for i in range(epochs):
    train(train_dataloader, model, loss_function, optimizer)
    train_loss, train_acc = test(train_dataloader, model, loss_function, optimizer)
    training_loss_history.append(train_loss)
    training_acc_history.append(train_acc)

    val_loss, val_acc = test(val_dataloader, model, loss_function, optimizer)
    val_loss_history.append(val_loss)
    val_acc_history.append(val_acc)

test_loss, test_acc = test(test_dataloader, model, loss_function, optimizer)
print(test_loss, test_acc)

#plt.plot(training_acc_history, label="innaccuracy")
#plt.plot(val_acc_history, label="val_innaccuracy")
#plt.legend()
#plt.show()

#plt.plot(training_loss_history, label="loss")
#plt.plot(val_loss_history, label="val_loss")
#plt.legend()
#plt.show()

torch.save({
    "weights": model.state_dict(),
    "x_mean": X_mean, "x_std": X_std,   # store these before you normalise X_tensor
}, "data/intercept_mlp.pt")