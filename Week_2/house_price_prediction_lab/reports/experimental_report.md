# Experimental Report: Linear Regression vs Neural Network for House Price Prediction

## 1. Abstract

This experiment compares a Linear Regression model and a Neural Network for predicting house prices using the California Housing dataset.

Both models use the same dataset, preprocessing procedure, and train-validation-test partitions.

The primary objective is to investigate whether increased model complexity improves predictive performance and generalization.

## 2. Research Questions

1. How well does Linear Regression model house prices?
2. Does a Neural Network capture additional nonlinear relationships?
3. Which model achieves lower test error?
4. Does lower training error necessarily imply better generalization?

## 3. Dataset Description

- Dataset: California Housing
- Input features: 8
- Target: Median house value
- Training split: 70%
- Validation split: 15%
- Test split: 15%

## 4. Methodology

### Model A: Linear Regression

- Linear mathematical relationship.
- Gradient descent optimization.
- Mean Squared Error loss.

### Model B: Neural Network

- Input layer: 8 neurons.
- Hidden layer 1: 64 neurons.
- Hidden layer 2: 32 neurons.
- Output layer: 1 neuron.
- Activation: ReLU.
- Optimization: Mini-batch gradient descent.
- Loss: Mean Squared Error.

## 5. Experimental Results

| Metric | Linear Regression | Neural Network |
|---|---|---|
| Training MSE | [Insert] | [Insert] |
| Validation MSE | [Insert] | [Insert] |
| Test MSE | [Insert] | [Insert] |
| Test RMSE | [Insert] | [Insert] |
| Test MAE | [Insert] | [Insert] |
| Test R² | [Insert] | [Insert] |

## 6. Analysis

Discuss:

- Which model achieved better predictive performance?
- Which model had the larger generalization gap?
- Did increased model complexity improve performance?
- Was either model underfitting or overfitting?
- What limitations exist in the dataset and methodology?

## 7. Research Findings

[Insert findings based on actual experimental results.]

## 8. Limitations

- Limited model configurations.
- Results depend on dataset sampling.
- Neural network performance depends on optimization settings.
- The dataset may not represent future housing markets.

## 9. Conclusion

The experiment demonstrates how different model families learn relationships from the same dataset.

The final model selection should be based on validation performance and independently evaluated test performance, rather than training error alone.

## 10. Future Work

- Implement Ridge and Lasso Regression.
- Experiment with different neural network architectures.
- Introduce Adam optimizer.
- Perform K-Fold Cross-Validation.
- Investigate regularization and early stopping.
- Study distribution shift.
