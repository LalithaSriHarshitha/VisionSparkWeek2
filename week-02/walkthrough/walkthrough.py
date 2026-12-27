"""
Sheet 3 walkthrough - reproduced with the supplied sample inputs.

Inputs (from the task's "Sample 8-value paired data"):
    study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    quiz_marks  = [42, 48, 55, 62, 68, 74, 81, 88]

Run:  python walkthrough.py
"""

import numpy as np

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

print("study_hours:", study_hours.tolist())
print("quiz_marks :", quiz_marks.tolist())
print()

# Descriptive statistics
print(f"mean                 : {np.mean(study_hours):.4f}")
print(f"median               : {np.median(study_hours):.4f}")
print(f"population variance  : {np.var(study_hours, ddof=0):.4f}   (divide by n)")
print(f"sample variance      : {np.var(study_hours, ddof=1):.4f}   (divide by n-1)")
print(f"population std       : {np.std(study_hours, ddof=0):.4f}")
print(f"sample std           : {np.std(study_hours, ddof=1):.4f}")
print()

# Dot product, covariance and correlation
print(f"dot(hours, marks)    : {np.dot(study_hours, quiz_marks):.4f}")
print(f"sample covariance    : {np.cov(study_hours, quiz_marks, ddof=1)[0, 1]:.4f}")
print(f"Pearson correlation  : {np.corrcoef(study_hours, quiz_marks)[0, 1]:.4f}")
print()

# Gradient descent: fit marks ~ w * hours + b by minimising MSE
w, b, lr = 0.0, 0.0, 0.01
n = len(study_hours)
for step in range(1, 1001):
    pred = w * study_hours + b
    err = pred - quiz_marks
    loss = np.mean(err ** 2)
    w -= lr * (2 / n) * np.dot(err, study_hours)
    b -= lr * (2 / n) * np.sum(err)
    if step in (1, 10, 100, 500, 1000):
        print(f"GD lr={lr}  step {step:>4}: loss = {loss:10.4f}   w = {w:.4f}  b = {b:.4f}")

slope, intercept = np.polyfit(study_hours, quiz_marks, 1)
print(f"\nClosed-form least squares: w = {slope:.4f}, b = {intercept:.4f}")
