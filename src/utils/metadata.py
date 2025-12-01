"""
Metadata utilities for TTS dataset preparation.

This module provides functions for working with metadata files,
including normalization of text for VITS training.
"""

from pathlib import Path
from typing import Optional
import logging

from .text_normalizer import normalize_batch


def normalize_metadata(
    dataset_dir: Path,
    verbose: bool = False
) -> dict:
    """
    Normalize text in metadata.csv using NVIDIA NeMo.
    
    Reads metadata in format: file|raw_text|raw_text
    Updates to format: file|raw_text|normalized_text
    
    This should be called AFTER verification and removal of failed segments,
    so we only normalize the final clean dataset.
    
    Args:
        dataset_dir: Path to dataset directory containing metadata.csv
        verbose: If True, show verbose output
    
    Returns:
        dict: Statistics about normalization
            {
                "total_lines": int,
                "normalized_lines": int,
                "errors": int,
                "error": Optional[str]
            }
    """
    metadata_file = dataset_dir / "metadata.csv"
    
    if not metadata_file.exists():
        return {
            "total_lines": 0,
            "normalized_lines": 0,
            "errors": 0,
            "error": "metadata.csv not found"
        }
    
    try:
        # Read all metadata lines
        with open(metadata_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        if not lines:
            return {
                "total_lines": 0,
                "normalized_lines": 0,
                "errors": 0,
                "error": None
            }
        
        print(f"\n🔤 Normalizing text with NVIDIA NeMo...")
        print(f"   Processing {len(lines)} entries...")
        
        # Parse metadata and collect texts
        metadata_entries = []
        raw_texts = []
        
        for line in lines:
            parts = line.strip().split('|')
            if len(parts) >= 2:
                filename = parts[0]
                raw_text = parts[1]
                metadata_entries.append({
                    "filename": filename,
                    "raw_text": raw_text,
                    "line": line
                })
                raw_texts.append(raw_text)
            else:
                # Invalid line - keep as is
                metadata_entries.append({
                    "filename": None,
                    "raw_text": None,
                    "line": line
                })
                raw_texts.append("")
        
        # Batch normalize all texts
        normalized_texts = normalize_batch(raw_texts, verbose=verbose)
        
        print(f"   ✓ Normalized {len(normalized_texts)} text entries")
        
        # Write updated metadata with normalized text
        normalized_count = 0
        error_count = 0
        
        with open(metadata_file, 'w', encoding='utf-8') as f:
            for entry, normalized in zip(metadata_entries, normalized_texts):
                if entry["filename"] is None:
                    # Invalid entry - write as is
                    f.write(entry["line"])
                    error_count += 1
                else:
                    # Write: filename|raw_text|normalized_text
                    f.write(f"{entry['filename']}|{entry['raw_text']}|{normalized}\n")
                    normalized_count += 1
        
        print(f"   ✓ Updated metadata.csv with normalized text")
        
        return {
            "total_lines": len(lines),
            "normalized_lines": normalized_count,
            "errors": error_count,
            "error": None
        }
    
    except Exception as e:
        logging.error(f"Failed to normalize metadata: {e}")
        return {
            "total_lines": 0,
            "normalized_lines": 0,
            "errors": 0,
            "error": str(e)
        }
