"""Metadata utilities"""

from pathlib import Path


def fix_metadata_format(metadata_path: str) -> None:
    """
    Convert metadata from 2-column format (filename|text) to 3-column format (filename|text|text).
    
    Args:
        metadata_path: Path to metadata.csv file
    """
    metadata_file = Path(metadata_path)
    
    if not metadata_file.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    
    with open(metadata_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    with open(metadata_file, 'w', encoding='utf-8') as f:
        for line in lines:
            parts = line.strip().split('|')
            if len(parts) == 2:
                # Convert: filename|text -> filename|text|text
                f.write(f"{parts[0]}|{parts[1]}|{parts[1]}\n")
            else:
                f.write(line)
    
    print("✅ Metadata converted to 3-column format")

