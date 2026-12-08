"""
Problem 1: k-means clustering where k = 2 for malignant / benign breast tumors
(Wisconsin Diagnostic Breast Cancer data)

To run this file (Python 3 with numpy and scikit-learn installed):
    put train.txt, train_values.txt, validate.txt, validate_values.txt
    in the same folder as this file, then run
        python3 Question_1_Abdou_.py

This code loads the training data and validation data into matrices, the using k-means, assigns each patient to the closest centroid. 
In order to classify each patient, we used the hint from problem 2, and gave each cluster a label +1 or -1. Then to validate the patients from the training data
we assigned each validation patient to the cluster closest to it's centroid.

AI Disclaimer : Claude was used to troubleshoot library imports for numpy and os, and wrote the path that reads the file

Author: Abdou Khadr Seck
"""
import os
import numpy as np
from sklearn.cluster import KMeans

# Look for the data files in the same folder as this script,
# no matter which folder the script is run from
os.chdir(os.path.dirname(os.path.abspath(__file__))) # Claude helped me fix file path reading with this line

# Read the training data into a matrix A (300 patients x 30 features)
# and the labels into a vector b (+1 malignant, -1 benign)

A = np.loadtxt('train.txt', delimiter=',')
b = np.loadtxt('train_values.txt')

# Read the validation data (260 patients) and their labels

Av = np.loadtxt('validate.txt', delimiter=',')
y = np.loadtxt('validate_values.txt')

print('')
print(f' Our Training data A has size {A.shape}, b has length {len(b)}')
print(f' The Validation data has size {Av.shape}')


# k-means picks k starting centroids
#   1. assign every patient to the closest centroid
#   2. move each centroid to the mean of the patients assigned to it
# until the centroids stop moving


# Scheme to classify the patients:
#   - each cluster gets the label (+1 or -1) based on whether majority of
#     the training patients in it are malignant (+1) or benign (-1)
#   - Each validation patient gets the label of the cluster whose
#     centroid is closest to it

def run_Kmeans(X, Xv, name):

    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
    lab = km.labels_          # cluster (0 or 1) of each training patient
    labv = km.predict(Xv)     # closest cluster (0 or 1) of each validation patient
    cluster = np.array([1 if np.sum(b[lab == j]) >= 0 else -1 for j in range(2)])

    ytr = cluster[lab]             # the labels for the training patients
    yp = cluster[labv]             # the predicted labels for the validation patients

    print('')
    print(f'--- {name} ---') # Just to keep things seperated in the output
    print('')

    print('Training data clusters:')
    for j in range(2):

        nm = np.sum((lab == j) & (b == 1))
        nb = np.sum((lab == j) & (b == -1))
        print('')

        print(f'Cluster {j}: {nm + nb} patients ({nm} malignant, {nb} benign)'
              f' -> labeled {cluster[j]:+d}')
        print('')  

    print(f'Training:   {np.sum(ytr != b)} of {len(b)} misclassified,'
          f' accuracy {100 * np.mean(ytr == b):.2f}%')
    
    print('')

    # Same count for the validation patients, using the cluster each one was assigned to
    print('Validation data clusters:')
    for j in range(2):

        nm = np.sum((labv == j) & (y == 1))
        nb = np.sum((labv == j) & (y == -1))
        print('')

        print(f'Cluster {j}: {nm + nb} patients ({nm} malignant, {nb} benign)'
              f' -> labeled {cluster[j]:+d}')
        print('')

    print(f'Validation: {np.sum(yp != y)} of {len(y)} misclassified,'
          f' accuracy {100 * np.mean(yp == y):.2f}%')
    
    print('')

    print(f'Malignant mistakenly called benign: {np.sum((y == 1) & (yp == -1))},'
          f' Benign mistakenly called malignant: {np.sum((y == -1) & (yp == 1))}')
    
    return yp


#  run k-means on the data
yp = run_Kmeans(A, Av, 'k-means on our data')
print('')
print('Predicted labels for the validation set:')
print(yp)