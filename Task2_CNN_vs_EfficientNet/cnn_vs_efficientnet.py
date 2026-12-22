import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
import matplotlib.pyplot as plt


def load_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    return (x_train, y_train), (x_test, y_test)


def build_custom_cnn(input_shape=(32, 32, 3), num_classes=10):
    model = models.Sequential([
        layers.Rescaling(1.0 / 255, input_shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_efficientnet(input_shape=(32, 32, 3), num_classes=10):
    inputs = layers.Input(shape=input_shape)
    x = layers.Resizing(96, 96)(inputs)
    x = preprocess_input(x)

    base_model = EfficientNetB0(include_top=False, weights="imagenet", input_tensor=x)
    base_model.trainable = False

    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def plot_comparison(hist_cnn, hist_eff, save_path="comparison_result.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(hist_cnn.history["val_accuracy"], label="Custom CNN")
    axes[0].plot(hist_eff.history["val_accuracy"], label="EfficientNetB0")
    axes[0].set_title("Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(hist_cnn.history["val_loss"], label="Custom CNN")
    axes[1].plot(hist_eff.history["val_loss"], label="EfficientNetB0")
    axes[1].set_title("Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


if __name__ == "__main__":
    (x_train, y_train), (x_test, y_test) = load_data()
    epochs = 5

    print("Training Custom CNN...")
    cnn_model = build_custom_cnn()
    hist_cnn = cnn_model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=64,
        validation_data=(x_test, y_test)
    )
    _, cnn_acc = cnn_model.evaluate(x_test, y_test, verbose=0)

    print("\nTraining EfficientNetB0...")
    eff_model = build_efficientnet()
    hist_eff = eff_model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=64,
        validation_data=(x_test, y_test)
    )
    _, eff_acc = eff_model.evaluate(x_test, y_test, verbose=0)

    print(f"\nCustom CNN Test Accuracy: {cnn_acc * 100:.2f}%")
    print(f"EfficientNetB0 Test Accuracy: {eff_acc * 100:.2f}%")

    plot_comparison(hist_cnn, hist_eff)