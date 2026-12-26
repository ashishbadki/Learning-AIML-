
import torch
import torch.nn as nn

# Simple neural network
model = nn.Linear(1, 1)

# Loss function
loss_fn = nn.MSELoss()

# Optimizer
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

# Training data
x = torch.tensor([[2.0]])
target = torch.tensor([[10.0]])

# Forward pass
prediction = model(x)

# Calculate loss
loss = loss_fn(prediction, target)

# Clear old gradients
optimizer.zero_grad()

# Backpropagation
loss.backward()

# Update model parameters
optimizer.step()

print("Prediction:", prediction.item())
print("Loss:", loss.item())


# 1. Forward Pass
#    Model makes a prediction.
# 2. Loss Calculation
#    Compare prediction with actual target.
# 3. Backward Pass
#    Automatic Differentiation calculates gradients.
# 4. Optimizer Step
#    Model parameters get updated.
# 5. Repeat
#    Training continues across batches and epochs.