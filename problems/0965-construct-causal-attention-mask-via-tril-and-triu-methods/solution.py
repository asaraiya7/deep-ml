import numpy as np


def softmax(X):
    X_norm = X - np.max(X, axis=-1, keepdims=True) 
    exp_X = np.exp(X_norm)

    return exp_X / (np.sum(exp_X, axis=-1, keepdims=True))

def causal_mask_attention(attn_weights: np.ndarray, method: str = 'tril') -> list:    
    """Apply causal masking two ways and return the resulting attention matrix as a nested list."""
    if method == 'tril':
        lower_ones = np.tri(attn_weights.shape[0], attn_weights.shape[0], dtype=int)
        attn_weights*= lower_ones
        attn_weights = attn_weights / (attn_weights.sum(axis=-1, keepdims=True))
    elif method == 'triu':
        upper_neg_infs = np.where(np.triu(np.ones_like(attn_weights), k=1), -np.inf, 0)
        attn_weights = np.log(attn_weights) 
        attn_weights+= upper_neg_infs
        attn_weights = softmax(attn_weights)
    else:
        raise ValueError(f"Unknown method {method}")
    
    return attn_weights.tolist()