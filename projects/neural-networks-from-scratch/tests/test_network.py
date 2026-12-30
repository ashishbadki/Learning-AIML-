import unittest
from src.activations import sigmoid, relu, tanh
from src.losses import mean_squared_error
from src.network import NeuralNetwork

class TestFoundations(unittest.TestCase):
    def test_activations(self):
        self.assertAlmostEqual(sigmoid(0), 0.5)
        self.assertEqual(relu(-3), 0.0)
        self.assertAlmostEqual(tanh(0), 0.0)

    def test_mse(self):
        self.assertAlmostEqual(mean_squared_error([2, 4], [1, 2]), 2.5)

    def test_network_output_shape(self):
        model = NeuralNetwork([2, 3, 1], ["tanh", "sigmoid"], seed=1)
        self.assertEqual(len(model.predict([0.2, 0.7])), 1)

    def test_xor_learns(self):
        data = [
            ([0.0, 0.0], [0.0]),
            ([0.0, 1.0], [1.0]),
            ([1.0, 0.0], [1.0]),
            ([1.0, 1.0], [0.0]),
        ]
        model = NeuralNetwork([2, 4, 1], ["sigmoid", "sigmoid"], seed=7)
        model.fit(data, epochs=12000, learning_rate=0.8, print_every=0)
        classes = [1 if model.predict(x)[0] >= 0.5 else 0 for x, _ in data]
        self.assertEqual(classes, [0, 1, 1, 0])

if __name__ == "__main__":
    unittest.main()
