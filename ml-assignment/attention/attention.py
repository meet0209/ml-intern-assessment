"""
Scaled Dot-Product Attention Implementation

This module implements the Scaled Dot-Product Attention mechanism
using only NumPy, without any deep learning frameworks.

The attention mechanism is defined as:
Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

Where:
- Q: Query matrix
- K: Key matrix
- V: Value matrix
- d_k: Dimension of the key vectors
"""

import numpy as np


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute Scaled Dot-Product Attention.
    
    This function implements the attention mechanism used in transformers:
    1. Compute attention scores: Q @ K^T
    2. Scale by sqrt(d_k)
    3. Apply mask (if provided)
    4. Apply softmax to get attention weights
    5. Multiply weights by values: attention_weights @ V
    
    Args:
        Q (numpy.ndarray): Query matrix of shape (..., seq_len_q, d_k)
        K (numpy.ndarray): Key matrix of shape (..., seq_len_k, d_k)
        V (numpy.ndarray): Value matrix of shape (..., seq_len_v, d_v)
                          Note: seq_len_k == seq_len_v
        mask (numpy.ndarray, optional): Mask array of shape (..., seq_len_q, seq_len_k)
                                       Values should be 0 for positions to attend to
                                       and large negative numbers (e.g., -1e9) for positions to ignore
    
    Returns:
        tuple: (output, attention_weights)
            - output: Attention output of shape (..., seq_len_q, d_v)
            - attention_weights: Attention probability distribution of shape (..., seq_len_q, seq_len_k)
    
    Example:
        >>> Q = np.random.randn(2, 10, 64)  # batch_size=2, seq_len=10, d_k=64
        >>> K = np.random.randn(2, 10, 64)
        >>> V = np.random.randn(2, 10, 64)
        >>> output, weights = scaled_dot_product_attention(Q, K, V)
        >>> output.shape
        (2, 10, 64)
    """
    
    # Step 1: Get the dimension of the key vectors (d_k)
    # This is the last dimension of K
    d_k = K.shape[-1]
    
    # Step 2: Compute attention scores using matrix multiplication Q @ K^T
    # The transpose swaps the last two dimensions
    # Shape: (..., seq_len_q, d_k) @ (..., d_k, seq_len_k) = (..., seq_len_q, seq_len_k)
    attention_scores = np.matmul(Q, K.transpose(0, 2, 1) if K.ndim == 3 else np.swapaxes(K, -2, -1))
    
    # Step 3: Scale the attention scores by dividing by sqrt(d_k)
    # This prevents the dot products from growing too large in magnitude
    scaled_attention_scores = attention_scores / np.sqrt(d_k)
    
    # Step 4: Apply mask if provided
    # The mask adds a large negative number to positions we want to ignore
    # After softmax, these positions will have probability close to 0
    if mask is not None:
        scaled_attention_scores = scaled_attention_scores + mask
    
    # Step 5: Apply softmax function to get attention weights
    # Softmax converts scores to a probability distribution (sums to 1)
    # We apply it along the last axis (over all key positions for each query)
    attention_weights = softmax(scaled_attention_scores, axis=-1)
    
    # Step 6: Multiply attention weights by values
    # This computes the weighted sum of values based on attention weights
    # Shape: (..., seq_len_q, seq_len_k) @ (..., seq_len_k, d_v) = (..., seq_len_q, d_v)
    output = np.matmul(attention_weights, V)
    
    return output, attention_weights


def softmax(x, axis=-1):
    """
    Compute softmax function using NumPy.
    
    The softmax function converts raw scores to probabilities.
    For numerical stability, we subtract the max value before exponentiation.
    
    softmax(x_i) = exp(x_i) / sum(exp(x_j) for all j)
    
    Args:
        x (numpy.ndarray): Input array
        axis (int): Axis along which to compute softmax (default: -1)
    
    Returns:
        numpy.ndarray: Softmax probabilities of the same shape as input
    """
    # Subtract max for numerical stability (prevents overflow)
    # This doesn't change the result because softmax(x) = softmax(x + c) for any constant c
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    
    # Compute exp(x) for each element
    exp_x = np.exp(x_shifted)
    
    # Divide by sum to get probabilities that sum to 1
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


if __name__ == "__main__":
    # Simple test
    print("Testing Scaled Dot-Product Attention...")
    
    # Create small test matrices
    Q = np.random.randn(2, 4, 8)  # batch_size=2, seq_len=4, d_k=8
    K = np.random.randn(2, 4, 8)
    V = np.random.randn(2, 4, 8)
    
    # Compute attention
    output, weights = scaled_dot_product_attention(Q, K, V)
    
    print(f"Input shapes: Q={Q.shape}, K={K.shape}, V={V.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {weights.shape}")
    print(f"\nSample attention weights (first batch, first query):\n{weights[0, 0, :]}")
    print(f"Sum of weights (should be 1.0): {np.sum(weights[0, 0, :]):.6f}")
