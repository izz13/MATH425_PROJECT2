"""Classification of Handwritten Digits using the SVD."""

# %% [markdown]
# # Classification of Handwritten Digits
#
# This notebook classifies handwritten digits using the singular value decomposition (SVD). The data has 4000 training images and 1000 test images. Each image is a 20 by 20 grayscale picture that has been flattened into a 400-dimensional vector.
#
# ## Setup
#
# Importing the libraries used throughout the notebook.

# %%
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# %% [markdown]
# ## Loading the Data
#
# The four data files are the training images, the training labels, the test images and the test labels. The paths are defined first, followed by a helper function that reads the files and the list of basis sizes (5, 10, 15 and 20) that we will test.

# %%
training_set = os.path.join("Datasets","handwriting_training_set.txt")
training_set_labels = os.path.join("Datasets", "handwriting_training_set_labels.txt")
test_set = os.path.join("Datasets", "handwriting_test_set.txt")
test_set_labels = os.path.join("Datasets", "handwriting_test_set_labels.txt")

# %%
KS = [5, 10, 15, 20]


def load(path):
    """Read a numeric text file that is comma or whitespace separated."""
    with open(path) as f:
        return np.loadtxt(line.replace(",", " ") for line in f)

# %% [markdown]
# Next, the images and labels are loaded. The labels come from a MATLAB-style file where the digit 0 is stored as 10, so taking each label modulo 10 converts it back to 0.

# %%
X_train = load(training_set)
X_test = load(test_set)
y_train = load(training_set_labels).ravel().astype(int) % 10
y_test = load(test_set_labels).ravel().astype(int) % 10

# %% [markdown]
# ## Part A: Classification Using the SVD
#
# The idea is to build a basis for each digit from the training set. A new image is assigned to the digit whose basis describes it best, meaning the one with the smallest residual after projecting the image onto that basis.
#
# ### Computing the SVD of Each Digit
#
# For each digit, the training images of that digit are collected as the columns of a matrix, and the SVD of that matrix is computed. The left singular vectors form the basis for the digit, and the singular values are saved for later.

# %%
U, S = [], []
for d in range(10):
    A = X_train[y_train == d].T
    U_d, S_d, _ = np.linalg.svd(A, full_matrices=False)
    U.append(U_d)
    S.append(S_d)

# %% [markdown]
# ### Classifying the Test Digits
#
# For each basis size k in 5, 10, 15 and 20, every test image is projected onto the first k singular vectors of each digit. The predicted digit is the one with the smallest residual.

# %%
Z = X_test.T                             # 400 x 1000
predictions = {}
for k in KS:
    residuals = np.array([
        np.linalg.norm(Z - U[d][:, :k] @ (U[d][:, :k].T @ Z), axis=0)
        for d in range(10)
    ])                                   # 10 x 1000
    predictions[k] = residuals.argmin(axis=0)

# %% [markdown]
# ### Task i: Accuracy as a Function of the Number of Basis Vectors
#
# The percentage of correctly classified test digits is printed and plotted for each basis size.

# %%
accuracy = [100 * np.mean(predictions[k] == y_test) for k in KS]
for k, acc in zip(KS, accuracy):
    print(f"k = {k:2d}: {acc:.2f}% correct")

plt.figure()
plt.plot(KS, accuracy, "o-")
plt.xticks(KS)
plt.xlabel("Number of basis vectors")
plt.ylabel("Correctly classified (%)")
plt.title("Accuracy vs. basis size")
plt.show()

# %% [markdown]
# ### Task ii: Are All Digits Equally Difficult to Classify?
#
# This section looks at the accuracy for each digit separately and at the confusion matrix for the best basis size. It also shows some of the misclassified test images so we can see how they were written.

# %%
print("\nAccuracy (%) by digit")
print("digit " + "".join(f"  k={k:<4d}" for k in KS))
for d in range(10):
    mask = y_test == d
    row = "".join(f"{100 * np.mean(predictions[k][mask] == d):8.1f}" for k in KS)
    print(f"{d:5d} {row}")

best_k = KS[int(np.argmax(accuracy))]
best = predictions[best_k]

confusion = np.zeros((10, 10), dtype=int)
np.add.at(confusion, (y_test, best), 1)
print(f"\nConfusion matrix for k = {best_k} (rows = true, columns = predicted)")
print(confusion)

wrong = np.flatnonzero(best != y_test)
fig, axes = plt.subplots(3, 5, figsize=(10, 7))
for ax in axes.flat:
    ax.axis("off")
for ax, i in zip(axes.flat, wrong):
    ax.imshow(X_test[i].reshape(20, 20, order="F"), cmap="gray")
    ax.set_title(f"true {y_test[i]}, pred {best[i]}")
fig.suptitle(f"Misclassified examples (k = {best_k})")
plt.show()

# %% [markdown]
# ### Task iii: Singular Values of the Different Classes
#
# The first 50 singular values of each digit are plotted on a log scale. If the singular values drop off at different rates for different digits, that suggests some digits may need more basis vectors than others.

# %%
plt.figure()
for d in range(10):
    plt.semilogy(range(1, 51), S[d][:50], label=str(d))
plt.xlabel("Index")
plt.ylabel("Singular value")
plt.title("First 50 singular values by digit")
plt.legend(title="Digit", ncol=2)

plt.show()

# %% [markdown]
# ## Part B: Two-Stage Algorithm
#
# The two-stage algorithm tries to save work by making a quick decision when possible. In the first stage, each test image is compared only to the first singular vector of each digit. If one digit has a residual that is clearly smaller than the rest, the image is classified as that digit. Otherwise, the full algorithm from Part A is used.
#
# ### Stage 1: Residuals Using the First Singular Vector
#
# Residuals are computed using only the first singular vector of each digit, along with the stage 1 prediction.

# %%
r1 = np.array([
    np.linalg.norm(Z - U[d][:, :1] @ (U[d][:, :1].T @ Z), axis=0)
    for d in range(10)
])
stage1_pred = r1.argmin(axis=0)

# %% [markdown]
# ### Combining the Stages and Choosing a Threshold
#
# To decide whether the stage 1 result is clear enough, we take the ratio of the smallest residual to the second smallest residual. If this ratio is below a threshold tau, the stage 1 prediction is kept. Otherwise the image goes on to stage 2, which uses the best basis size from Part A. The code tries a range of thresholds and records both the overall accuracy and the percentage of images that need stage 2. The Part A accuracy is shown for comparison.

# %%
smallest = np.sort(r1, axis=0)
ratio = smallest[0] / smallest[1]

taus = np.linspace(0.5, 1.0, 51)
two_stage_acc, stage2_pct = [], []
for tau in taus:
    confident = ratio < tau
    combined = np.where(confident, stage1_pred, predictions[best_k])
    two_stage_acc.append(100 * np.mean(combined == y_test))
    stage2_pct.append(100 * np.mean(~confident))

print(f"\nTwo-stage results (stage 2 uses k = {best_k})")
print("  tau   accuracy %   needing stage 2 %")
for i in range(0, len(taus), 5):
    print(f"{taus[i]:5.2f} {two_stage_acc[i]:10.2f} {stage2_pct[i]:15.1f}")
print(f"Part A accuracy for comparison: {max(accuracy):.2f}%")

plt.figure()
plt.plot(taus, two_stage_acc, label="Two-stage accuracy")
plt.plot(taus, stage2_pct, label="Images needing stage 2")
plt.axhline(max(accuracy), linestyle="--", color="gray", label="Part A accuracy")
plt.xlabel("Threshold tau")
plt.ylabel("Percent")
plt.title("Two-stage algorithm")
plt.legend()

plt.show()
