import matplotlib.pyplot as plt


def plot_losses(linear_losses, neural_losses):

    plt.figure(figsize=(10, 5))

    plt.plot(
        linear_losses,
        label="Linear Regression"
    )

    plt.plot(
        neural_losses,
        label="Neural Network"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Training MSE")

    plt.title("Training Loss Comparison")

    plt.legend()

    plt.grid(True)

    plt.savefig(
        "reports/training_loss.png",
        dpi=150
    )

    plt.show()