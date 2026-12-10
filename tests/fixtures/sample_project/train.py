"""샘플 실습: 간단한 학습 루프."""

from utils.helpers import load_data


def train(epochs: int = 3) -> float:
    data = load_data()
    loss = 1.0
    for epoch in range(epochs):
        loss = loss * 0.5
        print(f"epoch {epoch}: loss={loss:.3f}")
    return loss


if __name__ == "__main__":
    train()
