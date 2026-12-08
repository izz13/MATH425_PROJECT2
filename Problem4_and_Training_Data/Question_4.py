"""
Problem 4: Evolution of Partisanship in the United States Senate

How to run (Python 3 with numpy, pandas, and matplotlib installed):
    Place the Senate votes folder in the same directory as this
    file, then run:
        python3 Question_4.py

This code uses QR factorization from NumPy to find a least-squares
model for each year from 1990 to 2026. The first 80 senators are
used for training and the remaining 20 for validation.

We compare predicted party affiliations to actual affiliations,
calculate the percentage incorrectly classified, and plot the
results over time. Non-binary party affiliations are counted
as incorrect classifications.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path(__file__).resolve().parent / \
    "senate_votes_1990_2026_party_average_zero_filled"

years = range(1990, 2027)
errors = []

for year in years:

    # Read the CSV file for each year
    filename = folder / f"senate_votes_{year}.csv"
    data = pd.read_csv(filename)

    # Training set: first 80 senators
    A = data.iloc[:80, 3:].to_numpy(dtype=float)
    b = data.iloc[:80, 2].to_numpy(dtype=float)

    # Validation set: last 20 senators
    A_val = data.iloc[80:, 3:].to_numpy(dtype=float)
    b_val = data.iloc[80:, 2].to_numpy(dtype=float)

    # Part (a): QR least-squares algorithm
    Q, R = np.linalg.qr(A.T)

    if np.linalg.matrix_rank(R) == A.shape[0]:
        x = Q @ np.linalg.solve(R.T, b)
    else:
        z = np.linalg.lstsq(R.T, b, rcond=None)[0]
        x = Q @ z

    # Part (b): Predict party affiliation
    y = A_val @ x

    predicted = np.where(y >= 0, 1, -1)

    # Part (c): Calculate classification error
    incorrect = np.sum(predicted != b_val)
    percentage = (incorrect / len(b_val)) * 100

    errors.append(percentage)

    print(f"{year}: {percentage:.2f}% incorrectly classified")

# Plot the results
plt.figure(figsize=(12, 6))

plt.plot(years, errors, marker="o")

plt.xlabel("Year")
plt.ylabel("Percentage Incorrectly Classified (%)")
plt.title("Evolution of Partisanship in the United States Senate")

plt.xticks(range(1990, 2027, 4))
plt.xlim(1990, 2026)
plt.grid(True)

plt.tight_layout()
plt.savefig("senate_partisanship.png")
plt.show()
