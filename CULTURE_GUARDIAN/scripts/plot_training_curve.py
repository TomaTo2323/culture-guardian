import re
import matplotlib.pyplot as plt

log_path = "log/deberta_experiment/training.log"

train_loss, val_f1, test_f1 = [], [], []

with open(log_path, "r", encoding="utf-8") as f:
    for line in f:
        if "Train Loss:" in line:
            train_loss.append(float(re.findall(r"Train Loss: ([0-9.]+)", line)[0]))
        if "Val Metrics:" in line:
            val_f1.append(float(re.findall(r"'f1': ([0-9.]+)", line)[0]))
        if "Test Metrics:" in line:
            test_f1.append(float(re.findall(r"'f1': ([0-9.]+)", line)[0]))

epochs = range(1, len(train_loss) + 1)

plt.figure(figsize=(10, 6))
plt.plot(epochs, train_loss, marker='o', label='Train Loss')
plt.plot(epochs, val_f1, marker='s', label='Validation F1')
plt.plot(epochs, test_f1, marker='^', linestyle='--', label='Test F1')

plt.xlabel("Epoch")
plt.ylabel("Score / Loss")
plt.title("Training Progress (Train vs Validation vs Test)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()