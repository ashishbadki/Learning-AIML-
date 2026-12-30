from src.network import NeuralNetwork

XOR_DATA = [
    ([0.0, 0.0], [0.0]),
    ([0.0, 1.0], [1.0]),
    ([1.0, 0.0], [1.0]),
    ([1.0, 1.0], [0.0]),
]

def main():
    # 2 inputs -> 4 hidden neurons -> 1 output neuron
    model = NeuralNetwork([2, 4, 1], ["sigmoid", "sigmoid"], seed=7)
    model.fit(XOR_DATA, epochs=12000, learning_rate=0.8, print_every=2000)

    print("\\nXOR predictions")
    for inputs, target in XOR_DATA:
        probability = model.predict(inputs)[0]
        predicted_class = 1 if probability >= 0.5 else 0
        print(f"{inputs} -> probability={probability:.4f}, "
              f"class={predicted_class}, target={int(target[0])}")

if __name__ == "__main__":
    main()
