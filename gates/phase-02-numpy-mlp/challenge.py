"""Phase 2 Gate 挑战代码：只使用 NumPy 补全核心函数。"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path(__file__).parent


def make_xor_data(samples_per_cluster=150, seed=2026):
    """生成非线性二分类数据，并按 70% / 15% / 15% 划分数据集。"""
    rng = np.random.default_rng(seed)
    centers = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=np.float64)
    labels = np.array([0, 1, 1, 0], dtype=np.int64)
    x_parts, y_parts = [], []
    for center, label in zip(centers, labels):
        x_parts.append(center + rng.normal(0, 0.36, size=(samples_per_cluster, 2)))
        y_parts.append(np.full(samples_per_cluster, label, dtype=np.int64))
    x = np.vstack(x_parts)
    y = np.concatenate(y_parts)
    order = rng.permutation(len(x))
    x, y = x[order], y[order]
    n_train = int(0.70 * len(x))
    n_val = int(0.15 * len(x))
    return (
        x[:n_train], y[:n_train],
        x[n_train:n_train + n_val], y[n_train:n_train + n_val],
        x[n_train + n_val:], y[n_train + n_val:],
    )


def initialize_parameters(input_dim=2, hidden_dim=16, output_dim=2, seed=7):
    """初始化两层 MLP 的四组可训练参数。"""
    rng = np.random.default_rng(seed)
    return {
        # 两层权重都使用适合 ReLU 网络的 He 初始化：
        # 从均值为 0、标准差为 sqrt(2 / 输入维度) 的正态分布中取值。
        "W1": rng.normal(0, np.sqrt(2 / input_dim), size=(input_dim, hidden_dim)),
        "b1": np.zeros(hidden_dim),
        "W2": rng.normal(0, np.sqrt(2 / hidden_dim), size=(hidden_dim, output_dim)),
        "b2": np.zeros(output_dim),
    }


def forward(x, params):
    """请完成两层 MLP 的前向传播。"""
    raise NotImplementedError


def softmax_cross_entropy(logits, y):
    """请实现 Softmax Cross-Entropy。"""
    raise NotImplementedError


def backward(params, cache, probabilities, y):
    """请完成两层 MLP 的反向传播。"""
    raise NotImplementedError


def predict(x, params):
    logits, _ = forward(x, params)
    return np.argmax(logits, axis=1)


def accuracy(x, y, params):
    return np.mean(predict(x, params) == y)


def sgd_step(params, grads, learning_rate):
    """请使用 SGD 更新模型参数。"""
    raise NotImplementedError


class Adam:
    """一个小型 Adam 优化器，内部状态与 Day 45 的公式相对应。"""

    def __init__(self, params, learning_rate=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.step_count = 0
        self.m = {name: np.zeros_like(value) for name, value in params.items()}
        self.v = {name: np.zeros_like(value) for name, value in params.items()}

    def step(self, params, grads):
        """请使用 Adam 更新模型参数。"""
        raise NotImplementedError


def loss_for_params(x, y, params):
    logits, _ = forward(x, params)
    loss, _ = softmax_cross_entropy(logits, y)
    return loss


def numerical_gradient(x, y, params, parameter_name, index, h=1e-5):
    """使用中心差分检查某个参数元素的数值梯度。"""
    original = params[parameter_name][index]
    params[parameter_name][index] = original + h
    loss_plus = loss_for_params(x, y, params)
    params[parameter_name][index] = original - h
    loss_minus = loss_for_params(x, y, params)
    params[parameter_name][index] = original
    return (loss_plus - loss_minus) / (2 * h)


def relative_error(analytic, numeric):
    return abs(analytic - numeric) / max(1e-12, abs(analytic) + abs(numeric))


def gradient_check(x, y, params):
    """比较选定参数元素的解析梯度与数值梯度。"""
    logits, cache = forward(x, params)
    _, probabilities = softmax_cross_entropy(logits, y)
    grads = backward(params, cache, probabilities, y)
    checks = [("W1", (0, 0)), ("b1", (0,)), ("W2", (0, 0)), ("b2", (0,))]
    for name, index in checks:
        numeric = numerical_gradient(x, y, params, name, index)
        analytic = grads[name][index]
        print(
            name,
            index,
            "analytic=",
            analytic,
            "numeric=",
            numeric,
            "relative_error=",
            relative_error(analytic, numeric),
        )


def iterate_minibatches(x, y, batch_size, rng):
    order = rng.permutation(len(x))
    for start in range(0, len(x), batch_size):
        index = order[start:start + batch_size]
        yield x[index], y[index]


def train(
    x_train,
    y_train,
    x_val,
    y_val,
    params,
    optimizer="sgd",
    epochs=120,
    batch_size=32,
    learning_rate=0.05,
    seed=11,
):
    """运行已提供的训练循环，补全的核心函数会接入这个循环。"""
    rng = np.random.default_rng(seed)
    adam = Adam(params, learning_rate=learning_rate) if optimizer == "adam" else None
    history = {"train_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_val_accuracy = -np.inf
    best_params = None

    for _ in range(epochs):
        losses = []
        for xb, yb in iterate_minibatches(x_train, y_train, batch_size, rng):
            logits, cache = forward(xb, params)
            loss, probabilities = softmax_cross_entropy(logits, yb)
            grads = backward(params, cache, probabilities, yb)
            if optimizer == "sgd":
                sgd_step(params, grads, learning_rate)
            else:
                adam.step(params, grads)
            losses.append(loss)
        history["train_loss"].append(float(np.mean(losses)))
        history["train_accuracy"].append(float(accuracy(x_train, y_train, params)))
        history["val_accuracy"].append(float(accuracy(x_val, y_val, params)))
        if history["val_accuracy"][-1] > best_val_accuracy:
            best_val_accuracy = history["val_accuracy"][-1]
            best_params = {name: value.copy() for name, value in params.items()}
    return history, best_params


def plot_history(history, filename):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=160)
    axes[0].plot(history["train_loss"], color="#4C78A8")
    axes[0].set_title("training loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy")
    axes[1].plot(history["train_accuracy"], label="train", color="#4C78A8")
    axes[1].plot(history["val_accuracy"], label="validation", color="#F58518")
    axes[1].set_title("accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="运行 Phase 2 Gate Challenge")
    parser.add_argument(
        "--optimizer",
        choices=("sgd", "adam"),
        default="sgd",
        help="选择优化器，默认为 sgd",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="覆盖所选优化器的默认学习率",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    x_train, y_train, x_val, y_val, x_test, y_test = make_xor_data()
    params = initialize_parameters()

    # 首先在一个固定的小 batch 上通过数值梯度检查。
    gradient_check(x_train[:5], y_train[:5], params)

    default_learning_rates = {"sgd": 0.05, "adam": 0.01}
    learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else default_learning_rates[args.optimizer]
    )
    history, selected_params = train(
        x_train,
        y_train,
        x_val,
        y_val,
        params,
        optimizer=args.optimizer,
        learning_rate=learning_rate,
    )
    filename = f"gate2-{args.optimizer}-training-history.png"
    plot_history(history, filename)

    print("optimizer:", args.optimizer)
    print("learning rate:", learning_rate)
    print("train accuracy:", accuracy(x_train, y_train, selected_params))
    print("validation accuracy:", accuracy(x_val, y_val, selected_params))
    print(
        "test accuracy:",
        accuracy(x_test, y_test, selected_params),
    )
    print("training curve:", OUTPUT_DIR / filename)


if __name__ == "__main__":
    main()
