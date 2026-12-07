
"""
Problem 2: Least-squares classifier for malignant / benign breast tumors (Wisconsin Diagnostic Breast Cancer data)
 
How to run (Python 3 with numpy installed):
    put train.txt, train_values.txt, validate.txt, validate_values.txt
    in the same folder as this file, then run
        python3 Question_2_Abdou_.py
 
@author: Abdou Khadr Seck
"""
import os
import numpy as np
from numpy import linalg as la
 
# Look for the data files in the same folder as this script, no matter which folder the script is run from
# This helped fix the issues I had while running it
os.chdir(os.path.dirname(os.path.abspath(__file__)))
 
#Here we read the training data into a matrix A (300 patients x 30 features)
# and the labels into a vector b (+1 malignant, -1 benign)
A = np.loadtxt('train.txt', delimiter=',')
b = np.loadtxt('train_values.txt')
 
# Read the validation data (260 patients) and their exact labels
Av = np.loadtxt('validate.txt', delimiter=',')
y = np.loadtxt('validate_values.txt')
 
print('')
print(f'Training data A has size {A.shape}, b has length {len(b)}')
print(f'Validation data has size {Av.shape}')
 
# (a) Least-squares linear model using QR
# Find the QR factorization of A
Q, R = la.qr(A)
 
# Solve A x = b in the least-squares sense with QR,
# i.e. solve R xhat = Q'*b
xh = la.solve(R, Q.T @ b)  # xh is xhat, the coefficients of the model
 
print('')
print('(a) Least-squares coefficients xhat:')
print(xh)
 
 
# (b) Classifier: C(y) = +1 if the prediction is non-negative, -1 otherwise
def C(pred):
    return np.where(pred >= 0, 1, -1)
 
 
# Predict the validation set
yp = C(Av @ xh)
print('')
print('(b) Predicted labels for the validation set:')
print(yp)
 
# (c) Percentage of incorrectly classified samples
err_val = 100 * np.sum(yp != y) / len(y)
 
# Same thing on the training data, to compare
ytr = C(A @ xh)
err_tr = 100 * np.sum(ytr != b) / len(b)
 
print('')
print(f'(c) Validation: {np.sum(yp != y)} of {len(y)} misclassified')
print(f'    Percent incorrectly classified (validation) is {err_val:.2f}%')
print(f'    Success rate on validation data is {100 - err_val:.2f}%')
print('')
print(f'    Training: {np.sum(ytr != b)} of {len(b)} misclassified')
print(f'    Percent incorrectly classified (training) is {err_tr:.2f}%')
print(f'    Success rate on training data is {100 - err_tr:.2f}%')
print('')
 