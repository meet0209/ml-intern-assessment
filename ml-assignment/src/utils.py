"""
Utility functions for the N-Gram Language Model

This module contains helper functions for model evaluation and analysis.
"""

import numpy as np
from typing import List, Tuple


def calculate_perplexity(model, test_text: str) -> float:
    """
    Calculate perplexity of the model on test text.
    
    Perplexity measures how well the probability model predicts the test data.
    Lower perplexity indicates better performance.
    
    Formula: PP(W) = P(w1, w2, ..., wN)^(-1/N)
    
    Args:
        model: Trained TrigramModel instance
        test_text: Text to evaluate on
        
    Returns:
        float: Perplexity score (lower is better)
    """
    if not test_text or not test_text.strip():
        return float('inf')
    
    # Clean and tokenize test text
    cleaned = model._clean_text(test_text)
    sentences = model._tokenize_sentences(cleaned)
    
    total_log_prob = 0
    word_count = 0
    
    for sentence in sentences:
        for i in range(len(sentence) - model.n + 1):
            w1, w2, w3 = sentence[i], sentence[i+1], sentence[i+2]
            
            # Skip special tokens in evaluation
            if w3 in ['<SOS>', '<EOS>']:
                continue
            
            # Get probability
            if (w1 in model.probabilities and 
                w2 in model.probabilities[w1] and 
                w3 in model.probabilities[w1][w2]):
                prob = model.probabilities[w1][w2][w3]
                total_log_prob += np.log2(prob)
                word_count += 1
            else:
                # Assign small probability for unseen trigrams
                total_log_prob += np.log2(1e-10)
                word_count += 1
    
    if word_count == 0:
        return float('inf')
    
    # Calculate perplexity
    avg_log_prob = total_log_prob / word_count
    perplexity = 2 ** (-avg_log_prob)
    
    return perplexity


def compare_texts(model, texts: List[str]) -> List[Tuple[str, float]]:
    """
    Compare multiple texts and return their perplexities.
    
    Useful for analyzing which text is more similar to the training data.
    
    Args:
        model: Trained TrigramModel instance
        texts: List of text strings to compare
        
    Returns:
        List of tuples (text_preview, perplexity)
    """
    results = []
    for text in texts:
        preview = text[:50] + "..." if len(text) > 50 else text
        perp = calculate_perplexity(model, text)
        results.append((preview, perp))
    
    return sorted(results, key=lambda x: x[1])


def analyze_coverage(model, test_text: str) -> dict:
    """
    Analyze how much of the test text is covered by the trained model.
    
    Args:
        model: Trained TrigramModel instance
        test_text: Text to analyze
        
    Returns:
        dict: Statistics about coverage
    """
    cleaned = model._clean_text(test_text)
    sentences = model._tokenize_sentences(cleaned)
    
    total_trigrams = 0
    seen_trigrams = 0
    
    for sentence in sentences:
        for i in range(len(sentence) - model.n + 1):
            w1, w2, w3 = sentence[i], sentence[i+1], sentence[i+2]
            total_trigrams += 1
            
            if (w1 in model.probabilities and 
                w2 in model.probabilities[w1] and 
                w3 in model.probabilities[w1][w2]):
                seen_trigrams += 1
    
    coverage = (seen_trigrams / total_trigrams * 100) if total_trigrams > 0 else 0
    
    return {
        'total_trigrams': total_trigrams,
        'seen_trigrams': seen_trigrams,
        'unseen_trigrams': total_trigrams - seen_trigrams,
        'coverage_percent': coverage
    }
