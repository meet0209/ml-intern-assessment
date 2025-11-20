"""
Attention Visualization Utilities

This module provides visualization functions for attention mechanisms.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib


def visualize_attention(attention_weights, save_path=None):
    """
    Create a heatmap visualization of attention weights.
    
    Args:
        attention_weights (numpy.ndarray): Attention weights matrix (seq_len, seq_len)
        save_path (str, optional): Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    im = ax.imshow(attention_weights, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attention Weight', rotation=270, labelpad=20)
    
    # Set labels
    ax.set_xlabel('Key Position', fontsize=12)
    ax.set_ylabel('Query Position', fontsize=12)
    ax.set_title('Attention Weight Heatmap', fontsize=14, fontweight='bold')
    
    # Add grid
    ax.set_xticks(np.arange(attention_weights.shape[1]))
    ax.set_yticks(np.arange(attention_weights.shape[0]))
    ax.grid(which='minor', alpha=0.2)
    
    # Annotate cells with values
    for i in range(attention_weights.shape[0]):
        for j in range(attention_weights.shape[1]):
            text = ax.text(j, i, f'{attention_weights[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Attention heatmap saved to {save_path}")
    
    return fig


def compare_attention_masks(attention_no_mask, attention_with_mask, save_path=None):
    """
    Compare attention weights with and without masking.
    
    Args:
        attention_no_mask: Attention weights without mask
        attention_with_mask: Attention weights with mask
        save_path: Optional path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # No mask heatmap
    im1 = ax1.imshow(attention_no_mask, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    ax1.set_title('Attention (No Mask)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Key Position')
    ax1.set_ylabel('Query Position')
    plt.colorbar(im1, ax=ax1)
    
    # With mask heatmap
    im2 = ax2.imshow(attention_with_mask, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    ax2.set_title('Attention (Causal Mask)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Key Position')
    ax2.set_ylabel('Query Position')
    plt.colorbar(im2, ax=ax2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Comparison heatmap saved to {save_path}")
    
    return fig


if __name__ == "__main__":
    # Quick test
    print("Testing attention visualization...")
    
    # Create sample attention weights
    sample_weights = np.random.rand(5, 5)
    # Normalize to make it valid attention (rows sum to 1)
    sample_weights = sample_weights / sample_weights.sum(axis=1, keepdims=True)
    
    print("Sample attention weights:")
    print(sample_weights)
    
    print("\nTo visualize, run:")
    print("from visualization import visualize_attention")
    print("visualize_attention(attention_weights)")
