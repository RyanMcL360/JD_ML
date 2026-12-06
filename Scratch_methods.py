'''
Ryan McLister
Junior Design Final Project
From scratch methods created in machine learning course, ECE 1395
Methods from algorithms including logreg, linreg, ...
'''

import numpy as np

def computeCost_LinReg(X, y, theta):
    """Mean squared error cost for linear regression.

    X     : (m, n+1) feature matrix, bias column already included
    y     : (m,) or (m, 1) output vector
    theta : (n+1,) or (n+1, 1) parameter vector
    returns: scalar J
    """

    m = y.shape[0]                                      #number of training samples
    hypothesis = np.dot(X, theta)                       #hypothesis function
    J = (1/(2*m))*np.sum(np.square(hypothesis - y))     #cost function
    
    return J

def gradientDescent_LinReg(X, y, theta_init, alpha, num_iters):
    """Batch gradient descent for linear regression.

    returns: theta, cost_history  (cost recorded AFTER each update)
    """
    theta = np.array(theta_init, dtype=float).copy()   # do not modify the caller's array
    cost_history = np.zeros(num_iters)
    m= y.shape[0] #getting m for # of training sets
    for it in range(num_iters):
        #fully vectorized gradient descent function, with np.dot as matrix multiplication, np.transpose for X^T
        theta = theta - (alpha/m)*np.dot((np.transpose(X)),(np.dot(X,theta)-y))
        #computing the updated cost function
        cost_history[it] = computeCost_LinReg(X,y,theta)   #updated theta only thing that changes to calculate cost function
        pass
    return theta, cost_history

def normalEqn_LinReg(X, y):
    """Closed-form solution. Solve the system; do not form an explicit inverse."""
    XtX = np.dot(np.transpose(X), X)    #X^T@X
    Xty = np.dot(np.transpose(X), y)    #X^T@y
    theta = np.linalg.solve(XtX, Xty)   #np.linalg.solve to get theta
    return theta

def Reg_normalEqn_LinReg(X_train, y_train, lambda_val):
    """Regularized normal equation. The bias term is NOT regularized."""
    nplus1 = X_train.shape[1]       #number of cols of X_train
    I = np.eye(nplus1)              #create identity
    I[0,0] = 0                      #set first element in I' to 0
    return (np.linalg.pinv(np.transpose(X_train) @ X_train + lambda_val * I)) @ (np.transpose(X_train) @ y_train)

def sigmoid(z):
    """Sigmoid function. Must work for scalars, vectors and matrices."""
    return 1/(1+np.exp(-z))

def costFunction_LogReg(theta, X, y):
    """Logistic regression cost. Vectorized — no loop over samples."""
    m = X.shape[0]
    h = np.clip(sigmoid(X @ theta), 1e-12, 1 - 1e-12)   # guard against log(0)
    return -(1/m)*np.sum(y @ np.log(h) + (1-y) @ np.log(1 - h))


def gradFunction_LogReg(theta, X, y):
    """Gradient of the logistic regression cost. Returns a vector of length n+1."""
    m = X.shape[0]
    h = sigmoid(X @ theta)
    return (1/m)*(np.transpose(X) @ (h - y))

# ---------- Small helpers ----------
def add_bias(X):
    """Prepend a column of ones."""
    return np.hstack([np.ones((X.shape[0], 1)), X])


def predict_proba_LogReg(theta, X):
    """P(home win) for each row. X must already include the bias column."""
    return sigmoid(X @ theta)