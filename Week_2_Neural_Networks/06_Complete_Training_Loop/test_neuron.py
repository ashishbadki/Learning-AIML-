# Training data
X = [2,3,4,5]
Y = [5,6,7,8]

# Initialize parameters
w = 0.0
b = 0.0

learning_rate = 0.01
epochs = 1000

n = len(X)

for epoch in range(epochs):

    total_loss = 0.0

    dw = 0.0
    db = 0.0

    # Forward pass and gradient accumulation
    for x, y in zip(X, Y):

        prediction = w * x + b

        error = prediction - y

        total_loss += error ** 2

        dw += 2 * error * x
        db += 2 * error

    # Mean gradients
    loss = total_loss / n

    dw /= n
    db /= n

    # Gradient descent
    w -= learning_rate * dw
    b -= learning_rate * db

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch {epoch + 1}: "
            f"Loss={loss:.6f}, "
            f"Weight={w:.4f}, "
            f"Bias={b:.4f}"
        )

print("\nTraining completed!")
print("Learned weight:", w)
print("Learned bias:", b)

# Test prediction
test_x = 5.0
prediction = w * test_x + b

print("Prediction for x=5:", prediction)
