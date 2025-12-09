"""
Text quality filtering for dataset curation.
Detects troll submissions, repetition, spam, and low-quality text.
"""

import re
import json
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple, Optional
import string


# Load configuration
def _load_filter_config() -> Dict:
    """Load text filtering configuration from dataset.json."""
    config_path = Path(__file__).parent.parent.parent / "configs" / "dataset.json"
    
    if not config_path.exists():
        return {}
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    return config.get("text_filtering", {})


_CONFIG = _load_filter_config()


def _get_threshold(key: str, default):
    """Get threshold from config or use default."""
    return _CONFIG.get("detection_thresholds", {}).get(key, default)


def _get_weight(key: str, default: float) -> float:
    """Get scoring weight from config or use default."""
    return _CONFIG.get("scoring_weights", {}).get(key, default)


def _get_test_phrases() -> List[str]:
    """Get test phrases list from config."""
    return _CONFIG.get("test_phrases", [
        "test", "testing", "testing 123", "test test",
        "hello world", "sample", "example",
        "this is a test", "just testing", "testing testing", "test 123"
    ])


def _get_forbidden_words() -> List[str]:
    """Get forbidden words list from config."""
    return _CONFIG.get("forbidden_words", [])


def get_auto_exclude_forbidden() -> bool:
    """Check if forbidden words should be auto-excluded without review."""
    return _CONFIG.get("auto_exclude_forbidden", False)


def get_auto_exclude_zero_score() -> bool:
    """Check if zero-score entries should be auto-excluded without review."""
    return _CONFIG.get("auto_exclude_zero_score", False)


def detect_word_repetition(text: str, max_repeats: Optional[int] = None) -> Dict:
    """
    Detect repeated words in text.
    
    Args:
        text: Text to analyze
        max_repeats: Maximum allowed consecutive repetitions (uses config if None)
    
    Returns:
        Dict with detection results
    """
    if max_repeats is None:
        max_repeats = _get_threshold("word_repetition_max", 3)
    
    words = text.lower().split()
    
    if len(words) < 2:
        return {"detected": False, "max_repeats": 0, "pattern": None}
    
    max_consecutive = 1
    current_consecutive = 1
    repeated_word = None
    
    for i in range(1, len(words)):
        if words[i] == words[i-1]:
            current_consecutive += 1
            if current_consecutive > max_consecutive:
                max_consecutive = current_consecutive
                repeated_word = words[i]
        else:
            current_consecutive = 1
    
    detected = max_consecutive > max_repeats
    
    # Calculate exponential penalty based on repetition count
    # 4-10 reps: 1x (light, like "the the the the")
    # 11-20: 2x
    # 21-50: 4x
    # 51+: 8x (heavy spam)
    penalty_multiplier = 1
    if detected:
        if max_consecutive > 50:
            penalty_multiplier = 8
        elif max_consecutive > 20:
            penalty_multiplier = 4
        elif max_consecutive > 10:
            penalty_multiplier = 2
    
    return {
        "detected": detected,
        "max_repeats": max_consecutive,
        "pattern": repeated_word if detected else None,
        "penalty_multiplier": penalty_multiplier if detected else 0
    }


def detect_phrase_repetition(text: str, phrase_length: Optional[int] = None, max_repeats: Optional[int] = None) -> Dict:
    """
    Detect repeated phrases (n-grams) that appear consecutively.
    Only flags if same phrase appears back-to-back, not scattered throughout text.
    Also detects full sentence repetition patterns like "A B C! A B C! A B C!"
    
    Args:
        text: Text to analyze
        phrase_length: Length of phrase to check (uses config if None)
        max_repeats: Maximum allowed consecutive phrase repetitions (uses config if None)
    
    Returns:
        Dict with detection results
    """
    if phrase_length is None:
        phrase_length = _get_threshold("phrase_length", 2)
    if max_repeats is None:
        max_repeats = _get_threshold("phrase_repetition_max", 2)
    
    # Remove punctuation for cleaner matching
    import string
    text_clean = text.lower()
    for punct in string.punctuation:
        text_clean = text_clean.replace(punct, ' ')
    
    words = text_clean.split()
    
    if len(words) < phrase_length * 2:
        return {"detected": False, "max_repeats": 0, "pattern": None}
    
    # Method 1: Check for consecutive n-gram repetitions
    max_consecutive = 1
    current_consecutive = 1
    repeated_phrase = None
    prev_ngram = None
    
    for i in range(len(words) - phrase_length + 1):
        ngram = " ".join(words[i:i+phrase_length])
        
        if prev_ngram and ngram == prev_ngram:
            current_consecutive += 1
            if current_consecutive > max_consecutive:
                max_consecutive = current_consecutive
                repeated_phrase = ngram
        else:
            current_consecutive = 1
        
        prev_ngram = ngram
    
    # Method 2: Check for repeating sentence patterns
    # Try splitting text into chunks and see if chunks repeat
    if max_consecutive <= max_repeats:
        # Try different chunk sizes (3-10 words)
        for chunk_size in range(3, min(11, len(words) // 2 + 1)):
            chunks = []
            for i in range(0, len(words), chunk_size):
                chunk = " ".join(words[i:i+chunk_size])
                chunks.append(chunk)
            
            # Check if we have repeating consecutive chunks
            if len(chunks) >= 2:
                chunk_repeats = 1
                for i in range(1, len(chunks)):
                    if chunks[i] == chunks[i-1]:
                        chunk_repeats += 1
                        if chunk_repeats > max_consecutive:
                            max_consecutive = chunk_repeats
                            repeated_phrase = chunks[i-1]
                    else:
                        chunk_repeats = 1
    
    detected = max_consecutive > max_repeats
    
    # Calculate exponential penalty based on repetition count
    # 3-5 reps: 1x (light, like "Yes sir! Yes sir! Yes sir!")
    # 6-10: 2x
    # 11-20: 4x
    # 21+: 8x (heavy spam like "PIN SHALL RISE" x31)
    penalty_multiplier = 1
    if detected:
        if max_consecutive > 20:
            penalty_multiplier = 8
        elif max_consecutive > 10:
            penalty_multiplier = 4
        elif max_consecutive > 5:
            penalty_multiplier = 2
    
    return {
        "detected": detected,
        "max_repeats": max_consecutive,
        "pattern": repeated_phrase if detected else None,
        "penalty_multiplier": penalty_multiplier if detected else 0
    }


def detect_character_spam(text: str, min_length: Optional[int] = None) -> Dict:
    """
    Detect character repetition like 'aaaaa', 'hahaha', 'lololol'.
    Returns exponential penalty for longer repetitions.
    
    Args:
        text: Text to analyze
        min_length: Minimum length of repetition to flag (uses config if None)
    
    Returns:
        Dict with detection results and penalty multiplier
    """
    if min_length is None:
        min_length = _get_threshold("character_spam_min_length", 4)
    
    # Remove trailing ellipsis before checking (it's a truncation marker)
    text_to_check = text.rstrip('.').rstrip()
    
    # Pattern: same character or syllable repeated
    patterns = []
    max_repetition_length = 0
    
    # Single character repetition (aaaa, !!!!!)
    # Allow short repeated digits in numbers (like 10000) but flag excessive spam (100+ chars)
    single_char_pattern = r'(.)\1{' + str(min_length - 1) + ',}'
    single_matches = re.findall(single_char_pattern, text_to_check.lower())
    
    if single_matches:
        # Filter matches based on context
        for char in set(single_matches):
            if char.isdigit():
                # Find all occurrences of this repeated digit
                digit_pattern = re.escape(char * min_length)
                occurrences = re.finditer(digit_pattern + r'+', text_to_check.lower())
                
                for match in occurrences:
                    repeated_length = len(match.group())
                    max_repetition_length = max(max_repetition_length, repeated_length)
                    # Flag if excessively long (20+ repeated digits = spam)
                    if repeated_length >= 20:
                        patterns.append(f"{char * min_length}+")
                        break
                    # Skip if short enough to be legitimate (like "10000")
            else:
                # Non-digit characters: flag normally
                patterns.append(f"{char * min_length}+")
                # Find length of this repetition
                pattern_search = re.escape(char) + r'+'
                matches = re.findall(pattern_search, text_to_check.lower())
                if matches:
                    max_repetition_length = max(max_repetition_length, max(len(m) for m in matches))
    
    # Two-char pattern (haha, lolo) - need at least 4 repetitions to avoid false positives
    # This catches "hahahaha" (4x "ha") but not normal words like "ruining" ("in" appears 2x)
    two_char_pattern = r'(.{2})\1{3,}'  # {3,} means 4 or more total occurrences
    two_matches = re.findall(two_char_pattern, text_to_check.lower())
    
    if two_matches:
        patterns.extend([f"{pattern * 3}+" for pattern in set(two_matches)])
        for pattern in two_matches:
            # Find actual repetition count
            pattern_search = f"({re.escape(pattern)})+"
            matches = re.findall(pattern_search, text_to_check.lower())
            if matches:
                max_repetition_length = max(max_repetition_length, max(len(m) * len(pattern) for m in matches))
    
    detected = len(patterns) > 0
    
    # Calculate exponential penalty based on repetition length
    # 4-10 chars: 1x (light, like "hahaha")
    # 11-20: 2x
    # 21-50: 4x
    # 51+: 8x (heavy spam)
    penalty_multiplier = 1
    if detected:
        if max_repetition_length > 50:
            penalty_multiplier = 8
        elif max_repetition_length > 20:
            penalty_multiplier = 4
        elif max_repetition_length > 10:
            penalty_multiplier = 2
    
    return {
        "detected": detected,
        "patterns": patterns if detected else None,
        "penalty_multiplier": penalty_multiplier if detected else 0
    }


def detect_keyboard_mashing(text: str) -> Dict:
    """
    Detect random keyboard patterns like 'asdfghjkl', 'qwerty'.
    Returns exponential penalty for more patterns detected.
    
    Args:
        text: Text to analyze
    
    Returns:
        Dict with detection results, detected patterns, and penalty multiplier
    """
    text_lower = text.lower().replace(" ", "")
    
    # Known keyboard patterns
    keyboard_patterns = [
        "qwerty", "asdfgh", "zxcvbn",
        "qwertyuiop", "asdfghjkl", "zxcvbnm",
        "1234567890", "0987654321"
    ]
    
    detected_patterns = []
    
    for pattern in keyboard_patterns:
        if pattern in text_lower:
            detected_patterns.append(pattern)
        # Also check reverse
        if pattern[::-1] in text_lower:
            detected_patterns.append(pattern[::-1])
    
    # Check for sequential characters (abc, 123)
    # Use density-based threshold to account for text length
    # Normal English has ~1 sequence per 50 chars; spam has much higher density
    sequential_count = 0
    for i in range(len(text_lower) - 2):
        chars = text_lower[i:i+3]
        if len(chars) == 3:
            # Check if characters are sequential in ASCII
            if (ord(chars[1]) == ord(chars[0]) + 1 and 
                ord(chars[2]) == ord(chars[1]) + 1):
                sequential_count += 1
    
    # Calculate density: sequences per 50 characters
    # Flag if density > 3 sequences per 50 chars (or absolute minimum of 8 for short text)
    text_length = len(text_lower)
    density_threshold = max(8, (text_length / 50) * 3)
    
    if sequential_count >= density_threshold:
        detected_patterns.append("sequential_chars")
    
    detected = len(detected_patterns) > 0
    
    # Calculate exponential penalty based on number of patterns
    # 1-2 patterns: 1x (might be accidental)
    # 3-5 patterns: 2x
    # 6+ patterns: 4x (heavy keyboard mashing)
    penalty_multiplier = 1
    if detected:
        pattern_count = len(detected_patterns)
        if pattern_count >= 6:
            penalty_multiplier = 4
        elif pattern_count >= 3:
            penalty_multiplier = 2
    
    return {
        "detected": detected,
        "patterns": detected_patterns if detected else None,
        "penalty_multiplier": penalty_multiplier if detected else 0
    }


def detect_vowel_consonant_ratio(text: str) -> Dict:
    """
    Check if text has abnormal vowel/consonant ratio (too few vowels = gibberish).
    
    Args:
        text: Text to analyze
    
    Returns:
        Dict with analysis results
    """
    # Remove punctuation and spaces
    letters_only = ''.join(c for c in text.lower() if c.isalpha())
    
    if len(letters_only) < 5:
        return {"abnormal": False, "vowel_ratio": 0.0}
    
    vowels = "aeiou"
    vowel_count = sum(1 for c in letters_only if c in vowels)
    vowel_ratio = vowel_count / len(letters_only)
    
    # Check against config thresholds
    min_ratio = _get_threshold("vowel_ratio_min", 0.2)
    max_ratio = _get_threshold("vowel_ratio_max", 0.8)
    abnormal = vowel_ratio < min_ratio or vowel_ratio > max_ratio
    
    return {
        "abnormal": abnormal,
        "vowel_ratio": vowel_ratio
    }


def detect_spam_patterns(text: str) -> Dict:
    """
    Detect spam patterns like URLs, emails, excessive punctuation.
    Ignores trailing ellipsis (...) as it indicates text truncation.
    
    Args:
        text: Text to analyze
    
    Returns:
        Dict with detection results
    """
    flags = []
    
    # URL detection
    url_pattern = r'https?://|www\.|\.com|\.org|\.net'
    if re.search(url_pattern, text.lower()):
        flags.append("url")
    
    # Email detection
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    if re.search(email_pattern, text):
        flags.append("email")
    
    # Excessive punctuation
    punct_ratio = sum(1 for c in text if c in string.punctuation) / max(len(text), 1)
    max_punct_ratio = _get_threshold("punctuation_ratio_max", 0.3)
    if punct_ratio > max_punct_ratio:
        flags.append("excessive_punctuation")
    
    # Repeated punctuation (!!!!!, ?????)
    # Ignore trailing ellipsis (...) as it indicates text truncation
    text_without_trailing = text.rstrip('.').rstrip()
    repeated_punct = r'([!?]{3,})'
    if re.search(repeated_punct, text_without_trailing):
        flags.append("repeated_punctuation")
    
    # All caps (if more than 5 words)
    words = text.split()
    if len(words) > 5:
        caps_words = sum(1 for w in words if w.isupper() and len(w) > 1)
        max_caps_ratio = _get_threshold("caps_ratio_max", 0.7)
        if caps_words / len(words) > max_caps_ratio:
            flags.append("all_caps")
    
    detected = len(flags) > 0
    
    return {
        "detected": detected,
        "flags": flags if detected else None
    }


def detect_low_effort(text: str, min_chars: Optional[int] = None) -> Dict:
    """
    Detect low-effort submissions like single words or actual test phrases.
    
    Args:
        text: Text to analyze
        min_chars: Minimum character count (uses config if None)
    
    Returns:
        Dict with detection results
    """
    if min_chars is None:
        min_chars = _get_threshold("min_text_chars", 15)
    
    flags = []
    
    # Too short
    if len(text.strip()) < min_chars:
        flags.append("too_short")
    
    # Single word (excluding punctuation)
    # Count both alphabetic words and numeric tokens
    words = [w for w in text.split() if any(c.isalnum() for c in w)]
    if len(words) <= 1:
        flags.append("single_word")
    
    # Get test phrases from config
    test_phrases = _get_test_phrases()
    
    text_lower = text.lower().strip()
    
    # Check for exact matches or very close matches
    for phrase in test_phrases:
        if phrase == text_lower or (phrase in text_lower and len(text_lower) < len(phrase) + 10):
            flags.append("test_phrase")
            break
    
    detected = len(flags) > 0
    
    return {
        "detected": detected,
        "flags": flags if detected else None
    }


def detect_sequential_numbers(text: str, min_sequence: int = 5) -> Dict:
    """
    Detect sequential number patterns like \"1, 2, 3, 4, 5\" or \"418, 419, 420, 421\".
    Short sequences (5-10) are acceptable for learning, but long sequences are spam.
    Returns exponential penalty based on sequence length.
    
    Args:
        text: Text to analyze
        min_sequence: Minimum length of sequence to flag (default 5)
    
    Returns:
        Dict with detection results and penalty multiplier
    """
    # Extract all numbers from text
    numbers = [int(n) for n in re.findall(r'\b\d+\b', text)]
    
    if len(numbers) < min_sequence:
        return {"detected": False, "penalty_multiplier": 0}
    
    # Check for sequential patterns
    sequential_count = 1
    max_sequential = 1
    
    for i in range(1, len(numbers)):
        # Check if consecutive numbers differ by 1
        if numbers[i] == numbers[i-1] + 1:
            sequential_count += 1
            max_sequential = max(max_sequential, sequential_count)
        else:
            sequential_count = 1
    
    detected = max_sequential >= min_sequence
    
    # Calculate exponential penalty based on sequence length
    # 5-10: 1x penalty (light)
    # 11-20: 2x penalty
    # 21-50: 4x penalty  
    # 51-100: 8x penalty
    # 100+: 16x penalty (should drive score to 0)
    penalty_multiplier = 1
    if detected:
        if max_sequential > 100:
            penalty_multiplier = 16
        elif max_sequential > 50:
            penalty_multiplier = 8
        elif max_sequential > 20:
            penalty_multiplier = 4
        elif max_sequential > 10:
            penalty_multiplier = 2
    
    return {
        "detected": detected,
        "sequence_length": max_sequential if detected else None,
        "penalty_multiplier": penalty_multiplier if detected else 0
    }


def detect_forbidden_words(text: str) -> Dict:
    """
    Detect forbidden words/phrases that should exclude content.
    
    Args:
        text: Text to analyze
    
    Returns:
        Dict with detection results
    """
    forbidden_words = _get_forbidden_words()
    
    if not forbidden_words:
        return {"detected": False, "words": None}
    
    found_words = []
    text_upper = text.upper()
    
    for word in forbidden_words:
        # Case-insensitive whole word match
        if word.upper() in text_upper:
            found_words.append(word)
    
    detected = len(found_words) > 0
    
    return {
        "detected": detected,
        "words": found_words if detected else None
    }


def score_text_quality(text: str, verbose: bool = False) -> Dict:
    """
    Comprehensive text quality scoring.
    Combines all detection methods and returns overall score.
    
    Args:
        text: Text to analyze
        verbose: Include detailed breakdown
    
    Returns:
        Dict with score (0.0-1.0) and flags
    """
    # Run all checks
    word_rep = detect_word_repetition(text)
    phrase_rep = detect_phrase_repetition(text)
    char_spam = detect_character_spam(text)
    keyboard = detect_keyboard_mashing(text)
    vowel_ratio = detect_vowel_consonant_ratio(text)
    spam = detect_spam_patterns(text)
    low_effort = detect_low_effort(text)
    sequential = detect_sequential_numbers(text)
    forbidden = detect_forbidden_words(text)
    
    # Collect all flags
    flags = []
    
    if word_rep["detected"]:
        flags.append(f"word_repetition:{word_rep['pattern']}")
    
    if phrase_rep["detected"]:
        flags.append(f"phrase_repetition:{phrase_rep['pattern']}")
    
    if char_spam["detected"]:
        patterns = char_spam["patterns"]
        if patterns:
            flags.append(f"character_spam:{','.join(patterns[:3])}")  # Show first 3 patterns
        else:
            flags.append("character_spam")
    
    if keyboard["detected"]:
        # Include the detected pattern(s)
        patterns = keyboard["patterns"]
        if patterns:
            flags.append(f"keyboard_mashing:{','.join(patterns)}")
        else:
            flags.append("keyboard_mashing")
    
    if vowel_ratio["abnormal"]:
        flags.append(f"abnormal_vowel_ratio:{vowel_ratio['vowel_ratio']:.2f}")
    
    if spam["detected"]:
        flags.extend([f"spam:{f}" for f in spam["flags"]])
    
    if low_effort["detected"]:
        flags.extend([f"low_effort:{f}" for f in low_effort["flags"]])
    
    if sequential["detected"]:
        flags.append(f"sequential_numbers:{sequential['sequence_length']}")
    
    if forbidden["detected"]:
        flags.extend([f"forbidden:{word}" for word in forbidden["words"]])
    
    # Calculate score (start at 1.0, deduct for each issue)
    score = 1.0
    
    # Apply penalties based on config weights
    if word_rep["detected"]:
        # Apply exponential penalty based on repetition count
        base_weight = _get_weight("word_repetition", -0.4)
        penalty = base_weight * word_rep["penalty_multiplier"]
        score += penalty
    if phrase_rep["detected"]:
        # Apply exponential penalty based on repetition count
        base_weight = _get_weight("phrase_repetition", -0.3)
        penalty = base_weight * phrase_rep["penalty_multiplier"]
        score += penalty
    if keyboard["detected"]:
        # Apply exponential penalty based on pattern count
        base_weight = _get_weight("keyboard_mashing", -0.5)
        penalty = base_weight * keyboard["penalty_multiplier"]
        score += penalty
    if char_spam["detected"]:
        # Apply exponential penalty based on repetition length
        base_weight = _get_weight("character_spam", -0.2)
        penalty = base_weight * char_spam["penalty_multiplier"]
        score += penalty
    if vowel_ratio["abnormal"]:
        score += _get_weight("abnormal_vowel_ratio", -0.15)
    if spam["detected"]:
        score += _get_weight("spam_per_flag", -0.1) * len(spam["flags"])
    if low_effort["detected"]:
        score += _get_weight("low_effort_per_flag", -0.1) * len(low_effort["flags"])
    if sequential["detected"]:
        # Apply exponential penalty based on sequence length
        base_weight = _get_weight("sequential_numbers", -0.4)
        penalty = base_weight * sequential["penalty_multiplier"]
        score += penalty
    if forbidden["detected"]:
        score += _get_weight("forbidden_word", -0.6) * len(forbidden["words"])
    
    score = max(0.0, score)  # Clamp to 0
    
    result = {
        "score": round(score, 2),
        "flags": flags,
        "passed": score >= 0.5  # Threshold for "good" text
    }
    
    if verbose:
        result["details"] = {
            "word_repetition": word_rep,
            "phrase_repetition": phrase_rep,
            "character_spam": char_spam,
            "keyboard_mashing": keyboard,
            "vowel_consonant": vowel_ratio,
            "spam_patterns": spam,
            "low_effort": low_effort,
            "sequential_numbers": sequential
        }
    
    return result


def batch_score_texts(texts: List[str], show_progress: bool = True) -> List[Dict]:
    """
    Score multiple texts in batch.
    
    Args:
        texts: List of texts to analyze
        show_progress: Show progress bar
    
    Returns:
        List of scoring results
    """
    results = []
    
    if show_progress:
        from tqdm import tqdm
        texts = tqdm(texts, desc="Analyzing texts", unit="text")
    
    for text in texts:
        result = score_text_quality(text)
        results.append(result)
    
    return results
