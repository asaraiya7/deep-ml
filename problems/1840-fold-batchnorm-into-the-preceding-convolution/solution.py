import numpy as np

def fold_bn(W, b, gamma, beta, running_mean, running_var, eps=1e-5):
    # Compute W_fold 
    div = np.sqrt(running_var + eps)
    W = np.transpose(W, (1,2,3, 0))
    W_fold = W * (gamma / div)
    W_fold = np.transpose(W_fold, (3, 0, 1, 2))

    # Compute b_fold 
    if b is None:
        b = 0 
    b_fold = gamma * (b - running_mean) / div  + beta
    
    return (W_fold, b_fold)
