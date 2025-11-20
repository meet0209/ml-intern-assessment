"""
Trigram Language Model Implementation

This module implements a Trigram (N=3) Language Model from scratch.
The model learns statistical patterns from text and generates new text
based on the learned probabilities.
"""

import re
import numpy as np
from collections import defaultdict


class TrigramModel:
    """
    A Trigram Language Model that learns from text and generates new sentences.
    
    The model uses a sliding window of 3 words (trigram) to predict the next word
    based on the previous two words using conditional probabilities.
    """
    
    def __init__(self):
        """
        Initialize the Trigram Model.
        """
        self.n = 3  # N-gram size (trigram)
        # Nested dictionary to store n-gram counts: counts[w1][w2][w3] = count
        self.counts = {}
        # Nested dictionary to store probabilities: probabilities[w1][w2][w3] = P(w3 | w1, w2)
        self.probabilities = {}
        
    def fit(self, text: str):
        """
        Train the model on the provided text.
        
        This method performs:
        1. Text cleaning and preprocessing
        2. Tokenization
        3. N-gram counting
        4. Probability calculation
        
        Args:
            text (str): The training text corpus
        """
        # Handle empty text
        if not text or not text.strip():
            return
            
        # Step 1: Clean the text
        cleaned_text = self._clean_text(text)
        
        # Step 2: Tokenize into sentences
        sentences = self._tokenize_sentences(cleaned_text)
        
        # Step 3: Count n-grams
        self._count_ngrams(sentences)
        
        # Step 4: Calculate probabilities from counts
        self._calculate_probabilities()
        
    def _clean_text(self, text: str) -> str:
        """
        Clean and preprocess the input text.
        
        Steps:
        - Convert to lowercase
        - Remove punctuation except sentence-ending marks (. ? !)
        - Replace sentence-ending punctuation with <EOS> token
        
        Args:
            text (str): Raw input text
            
        Returns:
            str: Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Replace sentence-ending punctuation with <EOS> token
        text = re.sub(r'[.!?]+', ' <EOS> ', text)
        
        # Remove all other punctuation (keep only letters, spaces, and our special tokens)
        text = re.sub(r'[^a-z\s<>]', '', text)
        
        # Clean up extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def _tokenize_sentences(self, text: str) -> list:
        """
        Split text into sentences and tokenize each sentence.
        
        Args:
            text (str): Cleaned text
            
        Returns:
            list: List of tokenized sentences, each sentence is a list of words
        """
        sentences = []
        
        # Split by <EOS> token to get individual sentences
        raw_sentences = text.split('<EOS>')
        
        for sentence in raw_sentences:
            # Tokenize (split by whitespace)
            tokens = sentence.strip().split()
            
            # Skip empty sentences
            if tokens:
                # Add start-of-sentence tokens (N-1 = 2 for trigrams)
                padded_tokens = ['<SOS>'] * (self.n - 1) + tokens + ['<EOS>']
                sentences.append(padded_tokens)
        
        return sentences
    
    def _count_ngrams(self, sentences: list):
        """
        Count all n-grams in the sentences.
        
        For trigrams, we count sequences of 3 words (w1, w2, w3).
        The structure is: counts[w1][w2][w3] = count
        
        Args:
            sentences (list): List of tokenized and padded sentences
        """
        for sentence in sentences:
            # Create overlapping n-grams
            for i in range(len(sentence) - self.n + 1):
                # Get the trigram (w1, w2, w3)
                w1, w2, w3 = sentence[i], sentence[i+1], sentence[i+2]
                
                # Initialize nested dictionary structure if needed
                if w1 not in self.counts:
                    self.counts[w1] = {}
                if w2 not in self.counts[w1]:
                    self.counts[w1][w2] = {}
                if w3 not in self.counts[w1][w2]:
                    self.counts[w1][w2][w3] = 0
                
                # Increment count
                self.counts[w1][w2][w3] += 1
    
    def _calculate_probabilities(self):
        """
        Convert counts to conditional probabilities.
        
        For each context (w1, w2), calculate:
        P(w3 | w1, w2) = count(w1, w2, w3) / sum of all count(w1, w2, *)
        
        This gives us the probability distribution for the next word
        given the previous two words.
        """
        for w1 in self.counts:
            self.probabilities[w1] = {}
            
            for w2 in self.counts[w1]:
                # Calculate total count for context (w1, w2)
                total_count = sum(self.counts[w1][w2].values())
                
                # Calculate probabilities for each possible next word
                self.probabilities[w1][w2] = {}
                for w3, count in self.counts[w1][w2].items():
                    self.probabilities[w1][w2][w3] = count / total_count
    
    def generate(self, max_length: int = 50) -> str:
        """
        Generate new text using the trained model.
        
        Uses probabilistic sampling to select each next word based on
        the conditional probability distribution given the context.
        
        Args:
            max_length (int): Maximum number of words to generate
            
        Returns:
            str: Generated sentence
        """
        # Handle empty model
        if not self.probabilities:
            return ""
            
        # Initialize with start-of-sentence tokens
        context = ['<SOS>'] * (self.n - 1)
        generated = []
        
        for _ in range(max_length):
            # Get the current context (last N-1 words)
            w1, w2 = context[-2], context[-1]
            
            # Check if context exists in our model
            if w1 not in self.probabilities or w2 not in self.probabilities[w1]:
                # Context not found, stop generation
                break
            
            # Get probability distribution for next word
            prob_dist = self.probabilities[w1][w2]
            
            # Get words and their probabilities
            words = list(prob_dist.keys())
            probs = list(prob_dist.values())
            
            # Probabilistically sample the next word based on probabilities
            next_word = np.random.choice(words, p=probs)
            
            # If we hit end-of-sentence, stop
            if next_word == '<EOS>':
                break
            
            # Add to generated sequence
            generated.append(next_word)
            
            # Update context by sliding the window
            context.append(next_word)
        
        # Join generated words into a sentence
        return ' '.join(generated)
