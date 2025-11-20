"""
Demonstration of Scaled Dot-Product Attention

This script demonstrates the scaled dot-product attention mechanism
with sample Query, Key, and Value matrices.
"""

import numpy as np
from attention import scaled_dot_product_attention


def main():
    """
    Demonstrate the scaled dot-product attention function with sample data.
    """
    print("="*70)
    print("SCALED DOT-PRODUCT ATTENTION DEMONSTRATION")
    print("="*70)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Create sample Q, K, V matrices
    # Shape: (batch_size, sequence_length, embedding_dimension)
    batch_size = 4
    seq_length = 5
    embedding_dim = 8
    
    print(f"\nCreating sample matrices:")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Sequence length: {seq_length}")
    print(f"  - Embedding dimension (d_k): {embedding_dim}")
    
    # Initialize random matrices
    # In a real transformer, these would come from learned projections
    Q = np.random.randn(batch_size, seq_length, embedding_dim)
    K = np.random.randn(batch_size, seq_length, embedding_dim)
    V = np.random.randn(batch_size, seq_length, embedding_dim)
    
    print(f"\nMatrix shapes:")
    print(f"  - Q (Query):  {Q.shape}")
    print(f"  - K (Key):    {K.shape}")
    print(f"  - V (Value):  {V.shape}")
    
    # Compute attention without mask
    print("\n" + "-"*70)
    print("Computing attention (no mask)...")
    print("-"*70)
    
    output, attention_weights = scaled_dot_product_attention(Q, K, V)
    
    print(f"\nOutput shapes:")
    print(f"  - Attention output:  {output.shape}")
    print(f"  - Attention weights: {attention_weights.shape}")
    
    # Verify attention weights are valid probabilities
    print(f"\nVerification:")
    print(f"  - Attention weights sum to 1.0 for each query: {np.allclose(attention_weights.sum(axis=-1), 1.0)}")
    print(f"  - All weights are non-negative: {np.all(attention_weights >= 0)}")
    
    # Display attention weights for the first sequence in the first batch
    print(f"\n" + "="*70)
    print("ATTENTION WEIGHTS - First Sequence in Batch")
    print("="*70)
    print("\nThis shows how much each position attends to every other position.")
    print("Each row represents a query position, columns are key positions.")
    print("Values are probabilities (sum to 1.0 across each row).\n")
    
    # Format and print attention weights nicely
    first_batch_weights = attention_weights[0]
    print("Position     " + "".join([f"K{i:2d}    " for i in range(seq_length)]) + "  Sum")
    print("-" * (9 + seq_length * 8 + 6))
    
    for i in range(seq_length):
        row = first_batch_weights[i]
        row_str = f"Query {i}:    "
        row_str += "".join([f"{val:6.4f}  " for val in row])
        row_str += f" {row.sum():6.4f}"
        print(row_str)
    
    # Demonstrate with a causal mask (for autoregressive models)
    print("\n" + "="*70)
    print("ATTENTION WITH CAUSAL MASK")
    print("="*70)
    print("\nCausal mask prevents attending to future positions.")
    print("This is used in decoder-only models (like GPT).\n")
    
    # Create causal mask: positions can only attend to current and previous positions
    # Upper triangle (future positions) gets large negative values
    mask = np.triu(np.ones((seq_length, seq_length)) * -1e9, k=1)
    # Expand mask to match batch dimension
    mask = np.repeat(mask[np.newaxis, :, :], batch_size, axis=0)
    
    output_masked, attention_weights_masked = scaled_dot_product_attention(Q, K, V, mask=mask)
    
    print("Causal mask (applied to first batch):")
    print("  0.0 = can attend, -inf = cannot attend (future positions)\n")
    print(mask[0])
    
    print("\nAttention weights with causal mask (first sequence):")
    print("Notice: each position only attends to itself and previous positions.\n")
    
    first_batch_weights_masked = attention_weights_masked[0]
    print("Position     " + "".join([f"K{i:2d}    " for i in range(seq_length)]) + "  Sum")
    print("-" * (9 + seq_length * 8 + 6))
    
    for i in range(seq_length):
        row = first_batch_weights_masked[i]
        row_str = f"Query {i}:    "
        row_str += "".join([f"{val:6.4f}  " for val in row])
        row_str += f" {row.sum():6.4f}"
        print(row_str)
    
    print("\n" + "="*70)
    print("DEMONSTRATION COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
