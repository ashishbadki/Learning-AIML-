from src.network import NeuralNetwork

def main():
    # Simple normalized dataset: x = house size in 1000 sq ft units,
    # y = price in $100,000 units. Relationship: y = 2x.
    data = [
        ([1.0], [2.0]),
        ([1.5], [3.0]),
        ([2.0], [4.0]),
        ([2.5], [5.0]),
        ([3.0], [6.0]),
    ]
    model = NeuralNetwork([1, 1], ["linear"], seed=11)
    model.fit(data, epochs=3000, learning_rate=0.03, shuffle=False, print_every=500)

    x = [2.5]
    normalized_prediction = model.predict(x)[0]
    print(f"House size: {x[0] * 1000:.0f} sq ft")
    print(f"Predicted price: ${normalized_prediction * 100000:,.0f}")

if __name__ == "__main__":
    main()
