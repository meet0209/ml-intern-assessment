# Scaled Dot-Product Attention Implementation

This directory contains the implementation of Scaled Dot-Product Attention, the core mechanism used in Transformer architectures.

## Overview

Implements the attention formula from "Attention Is All You Need":

```
Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
```

**Constraint:** Pure NumPy implementation only (no TensorFlow, PyTorch, or other ML frameworks).

## Files

- **`attention.py`**: Core implementation of `scaled_dot_product_attention()` function
- **`demonstration.py`**: Comprehensive demonstration with sample matrices
- **`__init__.py`**: Package initialization

## How to Run

### Run the Demonstration

```bash
cd attention
python demonstration.py
```

### Expected Output

The demonstration will:
1. Create sample Q, K, V matrices (batch_size=4, seq_length=5, embedding_dim=8)
2. Compute attention without mask
3. Display attention weights for the first sequence
4. Apply causal mask and show masked attention
5. Verify all outputs are mathematically correct

**Sample output:**
```
Creating sample matrices:
  - Batch size: 4
  - Sequence length: 5
  - Embedding dimension (d_k): 8

Output shapes:
  - Attention output:  (4, 5, 8)
  - Attention weights: (4, 5, 5)

Verification:
  - Attention weights sum to 1.0 for each query: True
  - All weights are non-negative: True

ATTENTION WEIGHTS - First Sequence in Batch
Position     K0      K1      K2      K3      K4      Sum
Query 0:    0.2259  0.1050  0.3417  0.1674  0.1600   1.0000
Query 1:    0.0558  0.0852  0.3658  0.4044  0.0887   1.0000
...
```

## Usage in Code

```python
from attention import scaled_dot_product_attention
import numpy as np

# Create sample matrices
Q = np.random.randn(4, 10, 64)  # batch_size=4, seq_len=10, d_k=64
K = np.random.randn(4, 10, 64)
V = np.random.randn(4, 10, 64)

# Compute attention
output, attention_weights = scaled_dot_product_attention(Q, K, V)

# With causal mask (for autoregressive models)
mask = np.triu(np.ones((10, 10)) * -1e9, k=1)
output, attention_weights = scaled_dot_product_attention(Q, K, V, mask=mask)
```

## Implementation Details

### Function Signature

```python
def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Args:
        Q: Query matrix (..., seq_len_q, d_k)
        K: Key matrix (..., seq_len_k, d_k)
        V: Value matrix (..., seq_len_v, d_v)
        mask: Optional mask (..., seq_len_q, seq_len_k)
        
    Returns:
        output: Attended output (..., seq_len_q, d_v)
        attention_weights: Attention probabilities (..., seq_len_q, seq_len_k)
    """
```

### Key Features

✅ **Pure NumPy implementation** (no ML frameworks)  
✅ **Numerically stable softmax** (prevents overflow)  
✅ **Optional masking** support for causal/decoder attention  
✅ **Batch processing** with arbitrary batch dimensions  
✅ **Proper scaling** by sqrt(d_k) to prevent saturation  
✅ **Returns both output and weights** for visualization  

### Mathematical Correctness

All implementations verified:
- Attention weights are valid probabilities (sum to 1.0, non-negative)
- Correct output dimensions
- Causal masking prevents future token visibility
- Numerically stable for large values

## Design Rationale

See `../evaluation.md` for detailed explanations of:
- Why we scale by sqrt(d_k)
- How masking works
- Numerical stability considerations
- Step-by-step walkthrough of the implementation

---

**Note:** This is Task 2 (Optional) of the AI/ML Intern Assignment.
