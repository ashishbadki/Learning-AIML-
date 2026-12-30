#single neuron

x = 2.0
w = 3.0
b = 1.0

actual = 5.0

#Forward pass
prediction = w * x + b

#loss
loss = (prediction - actual) ** 2

#backward pass
dL_dprediction = 2 * (prediction - actual)

dL_dw = dL_dprediction * x
dL_db = dL_dprediction

print("Prediction:", prediction)
print("Loss:", loss)
print("Weight gradient:", dL_dw)
print("Bias gradient:", dL_db)