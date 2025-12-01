"""
Text normalization utilities using NVIDIA NeMo for VITS training.

This module provides text normalization for TTS training metadata,
converting raw transcriptions into normalized form suitable for VITS.
"""

from typing import Optional
import logging


# Module-level normalizer instance (singleton pattern)
_normalizer: Optional['Normalizer'] = None
_normalizer_initialized = False


def get_normalizer():
    """
    Get or initialize the NeMo text normalizer singleton.
    
    The normalizer is expensive to initialize, so we create it once
    and reuse it for all normalization calls.
    
    Returns:
        Normalizer: The NeMo normalizer instance
    
    Raises:
        ImportError: If nemo_text_processing is not installed
        RuntimeError: If normalizer initialization fails
    """
    global _normalizer, _normalizer_initialized
    
    if _normalizer_initialized:
        return _normalizer
    
    try:
        from nemo_text_processing.text_normalization.normalize import Normalizer
        import nemo_text_processing
        
        # Suppress NeMo logging by setting the internal logger to ERROR level
        if hasattr(nemo_text_processing, 'logging'):
            nemo_text_processing.logging.setLevel(logging.ERROR)
        
        # Also suppress all possible NeMo logger instances
        for logger_name in ['NeMo-text-processing', 'nemo_text_processing', 'nemo']:
            logger = logging.getLogger(logger_name)
            logger.setLevel(logging.ERROR)
            logger.propagate = False
            # Disable all handlers
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
        
        logging.info("Initializing NeMo text normalizer (this may take a moment)...")
        _normalizer = Normalizer(input_case='cased', lang='en')
        _normalizer_initialized = True
        logging.info("NeMo text normalizer initialized successfully")
        
        return _normalizer
        
    except ImportError as e:
        logging.error(
            "Failed to import nemo_text_processing. "
            "Please install it with: pip install nemo_text_processing pynini"
        )
        raise ImportError(
            "nemo_text_processing is required for text normalization. "
            "Install with: pip install nemo_text_processing pynini"
        ) from e
    
    except Exception as e:
        logging.error(f"Failed to initialize NeMo normalizer: {e}")
        raise RuntimeError(f"Failed to initialize NeMo normalizer: {e}") from e


def normalize_text(text: str, verbose: bool = False) -> str:
    """
    Normalize text using NVIDIA NeMo for VITS training.
    
    This function converts raw text into a normalized form suitable for
    TTS training by expanding abbreviations, numbers, dates, and other
    non-standard text into their spoken form.
    
    Examples:
        >>> normalize_text("Dr. Smith has 3 cats.")
        'Doctor Smith has three cats.'
        
        >>> normalize_text("The meeting is at 10:30 AM on Jan 1st, 2024.")
        'The meeting is at ten thirty A M on January first, two thousand twenty four.'
        
        >>> normalize_text("It costs $99.99!")
        'It costs ninety nine dollars and ninety nine cents!'
    
    Args:
        text: Raw text to normalize
        verbose: If True, enable verbose logging for normalization process
    
    Returns:
        str: Normalized text in spoken form
    
    Raises:
        ImportError: If NeMo dependencies are not installed
        RuntimeError: If normalization fails
    """
    if not text or not text.strip():
        return text
    
    try:
        normalizer = get_normalizer()
        
        # NeMo prints directly to stdout, so redirect it
        import sys
        import os
        
        old_stdout = sys.stdout
        
        try:
            if not verbose:
                # Redirect stdout to devnull to suppress print statements
                sys.stdout = open(os.devnull, 'w')
            
            # NeMo's normalize method returns a string
            normalized = normalizer.normalize(
                text,
                verbose=verbose,
                punct_post_process=True  # Keep punctuation in output
            )
        finally:
            if not verbose:
                sys.stdout.close()
            sys.stdout = old_stdout
        
        return normalized
        
    except Exception as e:
        logging.warning(
            f"Text normalization failed for text: '{text[:50]}...' "
            f"Error: {e}. Returning original text."
        )
        # Fallback: return original text if normalization fails
        return text


def normalize_batch(texts: list[str], verbose: bool = False) -> list[str]:
    """
    Normalize a batch of texts efficiently.
    
    This reuses the normalizer instance across multiple calls,
    which is more efficient than calling normalize_text repeatedly.
    
    Args:
        texts: List of raw texts to normalize
        verbose: If True, enable verbose logging
    
    Returns:
        list[str]: List of normalized texts
    
    Raises:
        ImportError: If NeMo dependencies are not installed
    """
    if not texts:
        return []
    
    try:
        normalizer = get_normalizer()
        
        # NeMo prints directly to stdout, so redirect it
        import sys
        import os
        
        old_stdout = sys.stdout
        
        try:
            if not verbose:
                # Redirect stdout to devnull to suppress print statements
                sys.stdout = open(os.devnull, 'w')
            
            normalized_texts = []
            for text in texts:
                if not text or not text.strip():
                    normalized_texts.append(text)
                    continue
                
                try:
                    normalized = normalizer.normalize(
                        text,
                        verbose=verbose,
                        punct_post_process=True
                    )
                    normalized_texts.append(normalized)
                except Exception as e:
                    # Re-enable stdout temporarily for warning
                    if not verbose:
                        temp_stdout = sys.stdout
                        sys.stdout = old_stdout
                        logging.warning(
                            f"Failed to normalize text: '{text[:50]}...' "
                            f"Error: {e}. Using original text."
                        )
                        sys.stdout = temp_stdout
                    else:
                        logging.warning(
                            f"Failed to normalize text: '{text[:50]}...' "
                            f"Error: {e}. Using original text."
                        )
                    normalized_texts.append(text)
        finally:
            if not verbose:
                sys.stdout.close()
            sys.stdout = old_stdout
        
        return normalized_texts
        
    except Exception as e:
        logging.error(f"Batch normalization failed: {e}")
        # Fallback: return original texts
        return texts


def reset_normalizer():
    """
    Reset the normalizer singleton.
    
    This is primarily useful for testing or if you need to
    reinitialize the normalizer with different settings.
    """
    global _normalizer, _normalizer_initialized
    _normalizer = None
    _normalizer_initialized = False
