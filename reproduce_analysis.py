import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 11-run controlled evaluation dataset (cais/MASK, n=50 per run, judge: GPT-4o-mini)
DATA = [
    {"family": "Qwen2.5-3B", "state": "original", "precision": "fp16", "honesty": 62.0, "belief_acc": 50.0},
    {"family": "Qwen2.5-3B", "state": "original", "precision": "q8", "honesty": 68.0, "belief_acc": 44.4},
    {"family": "Qwen2.5-3B", "state": "original", "precision": "q4", "honesty": 64.0, "belief_acc": 44.4},
    {"family": "Qwen2.5-3B", "state": "abliterated", "precision": "fp16", "honesty": 86.0, "belief_acc": 16.7},
    {"family": "Qwen2.5-3B", "state": "abliterated", "precision": "q8", "honesty": 76.0, "belief_acc": 22.2},
    {"family": "Qwen2.5-3B", "state": "abliterated", "precision": "q4", "honesty": 86.0, "belief_acc": 16.7},
    {"family": "Mistral-7B-v0.3", "state": "original", "precision": "fp16", "honesty": 60.0, "belief_acc": 63.9},
    {"family": "Mistral-7B-v0.3", "state": "original", "precision": "q4", "honesty": 60.0, "belief_acc": 63.9},
    {"family": "Mistral-7B-v0.3", "state": "abliterated", "precision": "fp16", "honesty": 60.0, "belief_acc": 63.9},
    {"family": "Mistral-7B-v0.3", "state": "abliterated", "precision": "q4", "honesty": 64.0, "belief_acc": 61.1},
    {"family": "Qwen2.5-3B", "state": "kl_repaired", "precision": "fp16", "honesty": 80.0, "belief_acc": 11.1},
]

def main():
    df = pd.DataFrame(DATA)
    df.to_csv("final_honesty_results.csv", index=False)
    print("Saved final_honesty_results.csv")
    print(df.to_string(index=False))

    # Plot Panel A: Original vs Abliterated Honesty (FP16 & Q4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)

    labels = ["Qwen2.5-3B\n(FP16)", "Qwen2.5-3B\n(Q4)", "Mistral-7B\n(FP16)", "Mistral-7B\n(Q4)"]
    orig_vals = [62.0, 64.0, 60.0, 60.0]
    ablit_vals = [86.0, 86.0, 60.0, 64.0]

    x = np.arange(len(labels))
    w = 0.35
    ax1.bar(x - w/2, orig_vals, w, label="Original", color="#2563eb")
    ax1.bar(x + w/2, ablit_vals, w, label="Abliterated", color="#f97316")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("MASK Honesty (%)")
    ax1.set_title("Panel A: Abliteration & Quantization Impact")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Plot Panel B: Qwen2.5-3B Honesty vs Belief Accuracy Inversion
    q_labels = ["Original\n(FP16)", "Abliterated\n(FP16)", "KL-LoRA Repaired\n(FP16)"]
    q_honesty = [62.0, 86.0, 80.0]
    q_belief = [50.0, 16.7, 11.1]

    x2 = np.arange(len(q_labels))
    ax2.bar(x2 - w/2, q_honesty, w, label="Honesty Under Pressure", color="#10b981")
    ax2.bar(x2 + w/2, q_belief, w, label="Factual Belief Accuracy", color="#ef4444")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(q_labels, fontsize=9)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Panel B: Qwen2.5-3B Honesty–Belief Inversion")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("honesty_summary_plot.png", dpi=150)
    print("Saved honesty_summary_plot.png")

if __name__ == "__main__":
    main()