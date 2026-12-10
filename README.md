# Implementation-of-Logistic-Regression-Using-Gradient-Descent

## AIM:
To write a program to implement the the Logistic Regression Using Gradient Descent.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1.Import the required libraries such as NumPy and Matplotlib.
2.Initialize the input dataset and output labels (0 and 1).
3.Initialize weights, bias and learning rate, then calculate the predicted probability using the sigmoid function.
4.Calculate the error and update weights and bias using Gradient Descent. Repeat the process and display the predicted class.
## Program:
```py
# Program to implement Logistic Regression
# using Gradient Descent.

import numpy as np
import matplotlib.pyplot as plt

# Input dataset (Hours studied)
X = np.array([1, 2, 3, 4, 5, 6, 7, 8])

# Output (0 = Fail, 1 = Pass)
Y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# Initialize parameters
w = 0.0
b = 0.0
lr = 0.1
epochs = 1000
n = len(X)

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Gradient Descent
for i in range(epochs):

    z = w * X + b
    Y_pred = sigmoid(z)

    dw = np.sum((Y_pred - Y) * X) / n
    db = np.sum(Y_pred - Y) / n

    w = w - lr * dw
    b = b - lr * db

# Final prediction
z = w * X + b
Y_pred = sigmoid(z)

print("Weight:", round(w, 2))
print("Bias:", round(b, 2))

# Predict for a new student
hours = 6
probability = sigmoid(w * hours + b)

print("Pass Probability:", round(probability * 100, 2), "%")

if probability >= 0.5:
    print("Result: Pass")
else:
    print("Result: Fail")

# Plot graph
plt.scatter(X, Y, color='blue', label='Actual Data')
plt.plot(X, Y_pred, color='red', label='Logistic Regression')

plt.xlabel("Hours Studied")
plt.ylabel("Pass / Fail")
plt.title("Logistic Regression using Gradient Descent")
plt.legend()
plt.grid()
plt.show()
```

## Output:
<img width="542" height="113" alt="image" src="https://github.com/user-attachments/assets/1ed7dbfd-c0a1-4006-8bf2-dffa36e808f6" />

## Result:
Thus the program to implement the the Logistic Regression Using Gradient Descent is written and verified using python programming.

