import numpy as np
X=np.array([500,800,1000,1200,1500],dtype=float)
y=np.array([25,40,50,60,75],dtype=float)
# initial weight and bias
w=0.02
b=3.0
learning_rate=0.0000005
iterations=1000
for i in range(iterations):
    y_pred = (w * X + b)
    n = len(X)
    dw = (2 / n) * np.sum(X * (y_pred - y))
    db = (2 / n) * np.sum(y_pred - y)
    w = w - learning_rate * dw
    b = b - learning_rate * db
    if i%100==0:
        mse = np.mean((y - y_pred) ** 2)
        print(f"iterations {i}: mse = {mse}")
print("final weight: ",w)
print("final bias: ",b)
