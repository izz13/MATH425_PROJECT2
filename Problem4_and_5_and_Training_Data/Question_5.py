
"""
Problem 5: Senate Party Classification Using SVD

How to run (Python 3 with numpy, pandas, and matplotlib installed):
    Place the Senate votes folder in the same directory as this
    file, then run:
        python3 Question_5.py
        
This code splits the training data by party and uses SVD
to construct a subspace for each party. We classify the
validation senators using projection errors and plot
the prediction accuracy from 1990 to 2026.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path(__file__).resolve().parent / \
    "senate_votes_1990_2026_party_average_zero_filled"

years = range(1990, 2027)
accuracies = []

# Choose the number of singular vectors
def choose_dimension(s):
    energy = np.cumsum(s ** 2) / np.sum(s ** 2)
    return np.searchsorted(energy, 0.90) + 1

# Folder for singular value plots
plot_folder = Path("singular_value_plots")
plot_folder.mkdir(exist_ok=True)

for year in years:

    filename = folder / f"senate_votes_{year}.csv"
    data = pd.read_csv(filename)

    # Training data
    A = data.iloc[:80, 3:].to_numpy(dtype=float)
    b = data.iloc[:80, 2].to_numpy(dtype=float)

    # Validation data
    A_val = data.iloc[80:, 3:].to_numpy(dtype=float)
    b_val = data.iloc[80:, 2].to_numpy(dtype=float)

    # Part (a): Split training data by party
    A_D = A[b == 1]
    A_R = A[b == -1]

    # Compute SVD for each party
    U_D, s_D, Vt_D = np.linalg.svd(
        A_D, full_matrices=False
    )

    U_R, s_R, Vt_R = np.linalg.svd(
        A_R, full_matrices=False
    )

    # Determine subspace dimensions
    k_D = choose_dimension(s_D)
    k_R = choose_dimension(s_R)

    # Construct orthonormal bases
    B_D = Vt_D[:k_D].T
    B_R = Vt_R[:k_R].T

    # Plot singular values for each party
    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, len(s_D) + 1),
        s_D, "bo-", label="Democrats"
    )

    plt.plot(
        range(1, len(s_R) + 1),
        s_R, "ro-", label="Republicans"
    )

    plt.axvline(k_D, color="blue", linestyle="--")
    plt.axvline(k_R, color="red", linestyle="--")

    plt.xlabel("Singular Value Index")
    plt.ylabel("Singular Value")
    plt.title(f"Singular Values for {year}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(plot_folder / f"singular_values_{year}.png")
    plt.close()

    # Part (b): Classify validation senators
    predictions = []

    for y in A_val:

        # Project onto each party subspace
        proj_D = B_D @ (B_D.T @ y)
        proj_R = B_R @ (B_R.T @ y)

        # Calculate projection errors
        error_D = np.linalg.norm(y - proj_D)
        error_R = np.linalg.norm(y - proj_R)

        # Choose the party with the smaller error
        if error_D <= error_R:
            predictions.append(1)
        else:
            predictions.append(-1)

    predictions = np.array(predictions)

    # Part (c): Calculate prediction accuracy
    correct = np.sum(predictions == b_val)
    accuracy = 100 * correct / len(b_val)

    accuracies.append(accuracy)

    print(
        f"{year}: Democrat dimension = {k_D}, "
        f"Republican dimension = {k_R}, "
        f"Accuracy = {accuracy:.2f}%"
    )

# Plot accuracy from 1990 to 2026
plt.figure(figsize=(12, 6))

plt.plot(years, accuracies, marker="o")

plt.xlabel("Year")
plt.ylabel("Classification Accuracy (%)")
plt.title("Senate Party Classification Using SVD")

plt.xticks(range(1990, 2027, 4))
plt.xlim(1990, 2026)
plt.ylim(0, 105)

plt.grid(True)
plt.tight_layout()
plt.savefig("senate_svd_accuracy.png")
plt.show()
