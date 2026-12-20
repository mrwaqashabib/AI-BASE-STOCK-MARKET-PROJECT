import sys
from auto_trainer import train_epoch_stream

ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 40

print(f"\n=== Live Yahoo Finance Training: {ticker} ({epochs} Epochs) ===\n")

last = None
for step in train_epoch_stream(ticker, period="2y", horizon=5, epochs=epochs, lr=0.15):
    last = step
    bar_len = 25
    filled = int(bar_len * step["epoch"] / step["epochs"])
    bar = "█" * filled + "░" * (bar_len - filled)
    print(
        f"\r[{bar}] Epoch {step['epoch']:02d}/{step['epochs']:02d} | "
        f"Loss: {step['loss']:.4f} | "
        f"Train Acc: {step['train_acc']:5.1f}% | "
        f"Test Acc: {step['test_acc']:5.1f}%",
        end="", flush=True
    )

print("\n")
if last:
    print(f"DONE -> Signal: {last['signal']} | 5D Profit Prob: {last['live_prob_up']:.1f}%")
    print(f"Train Rows: {last['train_samples']} | Test Rows: {last['test_samples']}")
    print("Saved to: /home/waqas/quantum-portfolio/training_log.csv\n")
else:
    print(f"Not enough Yahoo Finance data found for {ticker}.\n")
