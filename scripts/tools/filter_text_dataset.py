#!/usr/bin/env python3
"""
Text dataset filtering and curation tool.
Scans dataset metadata, filters out low-quality text, and provides interactive review.
"""

import sys
import json
import csv
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.text_filter import score_text_quality
from tqdm import tqdm


def load_config() -> Dict:
    """Load dataset configuration including text filtering settings."""
    config_path = Path(__file__).parent.parent.parent / "configs" / "dataset.json"
    
    if not config_path.exists():
        return {}
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    return config.get("text_filtering", {})


def load_metadata(metadata_path: Path) -> List[Dict]:
    """
    Load metadata CSV file.
    
    Args:
        metadata_path: Path to metadata.csv
    
    Returns:
        List of dicts with file and text
    """
    entries = []
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        # CSV format: filename,text or filename|text
        # Detect delimiter
        first_line = f.readline()
        f.seek(0)
        
        delimiter = '|' if '|' in first_line else ','
        
        reader = csv.reader(f, delimiter=delimiter)
        
        for row in reader:
            if len(row) >= 2:
                entries.append({
                    "file": row[0],
                    "text": row[1]
                })
    
    return entries


def analyze_dataset(metadata_path: Path, output_path: Path) -> Dict:
    """
    Analyze all texts in dataset and save quality report.
    
    Args:
        metadata_path: Path to metadata file
        output_path: Path to save analysis JSON
    
    Returns:
        Analysis results dict
    """
    print("=" * 70)
    print("TEXT QUALITY ANALYSIS")
    print("=" * 70)
    
    # Load metadata
    print(f"\n📂 Loading metadata: {metadata_path}")
    entries = load_metadata(metadata_path)
    print(f"✓ Loaded {len(entries)} entries")
    
    # Analyze each entry
    print("\n🔍 Analyzing text quality...")
    
    # Check if auto-exclude is enabled
    config = load_config()
    auto_exclude_forbidden = config.get("auto_exclude_forbidden", False)
    auto_exclude_zero = config.get("auto_exclude_zero_score", False)
    
    if auto_exclude_forbidden:
        print("⚠️  Auto-exclude forbidden words: ENABLED")
    if auto_exclude_zero:
        print("⚠️  Auto-exclude zero-score entries: ENABLED")
    
    results = {}
    auto_excluded_forbidden_count = 0
    auto_excluded_zero_count = 0
    
    for entry in tqdm(entries, desc="Processing", unit="text"):
        file = entry["file"]
        text = entry["text"]
        
        score_result = score_text_quality(text, verbose=True)
        
        # Check if has forbidden words or zero score
        has_forbidden = any(flag.startswith("forbidden:") for flag in score_result["flags"])
        is_zero_score = score_result["score"] == 0.0
        
        # Determine if auto-excluded
        selected = score_result["passed"]  # Auto-select passed entries
        if auto_exclude_forbidden and has_forbidden:
            selected = False
            auto_excluded_forbidden_count += 1
        elif auto_exclude_zero and is_zero_score:
            selected = False
            auto_excluded_zero_count += 1
        
        results[file] = {
            "text": text,
            "score": score_result["score"],
            "passed": score_result["passed"],
            "flags": score_result["flags"],
            "selected": selected,
            "details": score_result.get("details", {}),
            "notes": ""
        }
    
    # Statistics
    passed = sum(1 for r in results.values() if r["passed"])
    failed = len(results) - passed
    avg_score = sum(r["score"] for r in results.values()) / len(results)
    
    analysis = {
        "metadata_file": str(metadata_path),
        "total_entries": len(results),
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / len(results) * 100, 1),
        "avg_score": round(avg_score, 2),
        "auto_excluded_forbidden": auto_excluded_forbidden_count,
        "auto_excluded_zero_score": auto_excluded_zero_count,
        "results": results
    }
    
    # Save results
    print(f"\n💾 Saving analysis: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    
    # Display summary
    print("\n" + "=" * 70)
    print("ANALYSIS SUMMARY")
    print("=" * 70)
    print(f"Total entries:  {len(results)}")
    print(f"Passed:         {passed} ({analysis['pass_rate']}%)")
    print(f"Failed:         {failed}")
    if auto_excluded_forbidden_count > 0:
        print(f"Auto-excluded:  {auto_excluded_forbidden_count} (forbidden words)")
    if auto_excluded_zero_count > 0:
        print(f"Auto-excluded:  {auto_excluded_zero_count} (zero score)")
    print(f"Average score:  {avg_score:.2f}")
    print(f"\nAnalysis saved: {output_path}")
    print("=" * 70)
    
    return analysis


def show_quality_report(analysis: Dict, show_all: bool = False, limit: int = 20):
    """
    Display quality report with examples.
    
    Args:
        analysis: Analysis results
        show_all: Show all entries or just failed ones
        limit: Maximum entries to show
    """
    print("\n" + "=" * 70)
    print("QUALITY REPORT")
    print("=" * 70)
    
    results = analysis["results"]
    
    # Get entries to show
    if show_all:
        entries = list(results.items())
        title = "All Entries"
    else:
        entries = [(f, r) for f, r in results.items() if not r["passed"]]
        title = "Failed Entries"
    
    # Sort by score (lowest first)
    entries.sort(key=lambda x: x[1]["score"])
    
    print(f"\n{title} (showing {min(len(entries), limit)} of {len(entries)}):\n")
    
    for file, result in entries[:limit]:
        score = result["score"]
        text = result["text"]
        flags = result["flags"]
        
        # Color based on score
        if score >= 0.7:
            status = "✓ GOOD"
        elif score >= 0.5:
            status = "⚠ WARN"
        else:
            status = "✗ FAIL"
        
        print(f"{status} [{score:.2f}] {file}")
        print(f"   Text: {text[:80]}{'...' if len(text) > 80 else ''}")
        if flags:
            print(f"   Flags: {', '.join(flags)}")
        print()


def auto_select(analysis: Dict, threshold: float = 0.5) -> int:
    """
    Auto-select entries based on score threshold.
    
    Args:
        analysis: Analysis results
        threshold: Minimum score to select
    
    Returns:
        Number of selected entries
    """
    results = analysis["results"]
    selected_count = 0
    
    for file, result in results.items():
        if result["score"] >= threshold:
            result["selected"] = True
            selected_count += 1
        else:
            result["selected"] = False
    
    return selected_count


def interactive_review(analysis: Dict):
    """
    Interactive review of entries.
    
    Args:
        analysis: Analysis results
    """
    results = analysis["results"]
    
    # Filter to only reviewable entries (skip auto-excluded: forbidden OR zero score)
    reviewable = {k: v for k, v in results.items() 
                  if not (v.get("selected") == False and 
                         (any(flag.startswith("forbidden:") for flag in v["flags"]) or
                          v.get("score") == 0.0))}
    
    if len(reviewable) < len(results):
        auto_excluded = len(results) - len(reviewable)
        auto_excluded_forbidden = analysis.get("auto_excluded_forbidden", 0)
        auto_excluded_zero = analysis.get("auto_excluded_zero_score", 0)
        
        exclusion_types = []
        if auto_excluded_forbidden > 0:
            exclusion_types.append(f"{auto_excluded_forbidden} forbidden words")
        if auto_excluded_zero > 0:
            exclusion_types.append(f"{auto_excluded_zero} zero-score")
        
        if exclusion_types:
            print(f"\n🚫 Skipping {auto_excluded} auto-excluded entries ({', '.join(exclusion_types)})")
        else:
            print(f"\n🚫 Skipping {auto_excluded} auto-excluded entries")
    
    entries = list(reviewable.items())
    
    # Sort by score (lowest first for review)
    entries.sort(key=lambda x: x[1]["score"])
    
    print("\n" + "=" * 70)
    print("INTERACTIVE REVIEW")
    print("=" * 70)
    print("\nCommands: (k)eep, (r)emove, (s)kip, (q)uit, (h)elp")
    print("=" * 70)
    
    index = 0
    changes_made = 0
    
    while index < len(entries):
        file, result = entries[index]
        
        # Display entry
        print(f"\n[{index + 1}/{len(entries)}]")
        print(f"File:     {file}")
        print(f"Score:    {result['score']:.2f}")
        print(f"Status:   {'✓ SELECTED' if result['selected'] else '✗ EXCLUDED'}")
        print(f"Text:     {result['text']}")
        
        if result['flags']:
            print(f"Flags:    {', '.join(result['flags'])}")
        
        # Get command
        command = input("\nAction [(k)eep/(r)emove/(s)kip/(q)uit]: ").strip().lower()
        
        if command in ['k', 'keep']:
            if not result['selected']:
                result['selected'] = True
                changes_made += 1
                print("→ Marked as SELECTED")
            index += 1
        elif command in ['r', 'remove']:
            if result['selected']:
                result['selected'] = False
                changes_made += 1
                print("→ Marked as EXCLUDED")
            index += 1
        elif command in ['s', 'skip']:
            index += 1
        elif command in ['q', 'quit']:
            break
        elif command in ['h', 'help']:
            print("\nCommands:")
            print("  k, keep   - Mark entry as selected")
            print("  r, remove - Mark entry as excluded")
            print("  s, skip   - Skip to next entry")
            print("  q, quit   - Exit review")
        else:
            print("Invalid command. Press 'h' for help.")
    
    print(f"\n✓ Review complete. {changes_made} changes made.")


def export_selection(analysis: Dict, output_dir: Path, copy_audio: bool = False):
    """
    Export selected entries to new metadata file.
    
    Args:
        analysis: Analysis results
        output_dir: Output directory for filtered dataset
        copy_audio: Whether to copy audio files (not implemented yet)
    """
    results = analysis["results"]
    selected = [(f, r) for f, r in results.items() if r["selected"]]
    
    print("\n" + "=" * 70)
    print("EXPORTING SELECTION")
    print("=" * 70)
    
    if not selected:
        print("❌ No entries selected!")
        return
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Write metadata
    metadata_path = output_dir / "selected_metadata.csv"
    
    print(f"\n📝 Writing metadata: {metadata_path}")
    with open(metadata_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter='|')
        for file, result in selected:
            writer.writerow([file, result["text"]])
    
    print(f"✓ Exported {len(selected)} entries")
    
    # Save selection JSON for reference
    selection_json = output_dir / "selection_info.json"
    selection_data = {
        "total_entries": len(results),
        "selected_entries": len(selected),
        "selection_rate": round(len(selected) / len(results) * 100, 1),
        "files": [f for f, _ in selected]
    }
    
    with open(selection_json, 'w', encoding='utf-8') as f:
        json.dump(selection_data, f, indent=2)
    
    print(f"✓ Selection info: {selection_json}")
    
    print("\n" + "=" * 70)
    print(f"✅ Export complete: {output_dir}")
    print(f"   Selected: {len(selected)} / {len(results)} entries")
    print(f"   Selection rate: {selection_data['selection_rate']}%")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Filter text dataset based on quality metrics"
    )
    parser.add_argument(
        "--metadata",
        type=str,
        required=True,
        help="Path to metadata.csv file"
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Analyze dataset and generate quality report"
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Interactive review of entries"
    )
    parser.add_argument(
        "--export",
        type=str,
        help="Export selected entries to directory"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Quality threshold for auto-selection (0.0-1.0, default: from config or 0.5)"
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Show quality report"
    )
    parser.add_argument(
        "--analysis-file",
        type=str,
        help="Load existing analysis JSON file"
    )
    
    args = parser.parse_args()
    
    # Load config
    config = load_config()
    
    # Use threshold from args, or config, or default
    threshold = args.threshold
    if threshold is None:
        threshold = config.get("quality_threshold", 0.5)
    
    metadata_path = Path(args.metadata)
    
    if not metadata_path.exists():
        print(f"❌ Metadata file not found: {metadata_path}")
        sys.exit(1)
    
    # Determine analysis file path
    if args.analysis_file:
        analysis_path = Path(args.analysis_file)
    else:
        analysis_path = metadata_path.parent / "text_quality_analysis.json"
    
    # Load or create analysis
    if args.analyze or not analysis_path.exists():
        # Perform fresh analysis
        analysis = analyze_dataset(metadata_path, analysis_path)
    else:
        # Load existing analysis
        print(f"📂 Loading existing analysis: {analysis_path}")
        with open(analysis_path, 'r', encoding='utf-8') as f:
            analysis = json.load(f)
        print(f"✓ Loaded analysis for {analysis['total_entries']} entries")
    
    # Show report
    if args.report or args.analyze:
        show_quality_report(analysis, show_all=False, limit=20)
    
    # Interactive review
    if args.review:
        interactive_review(analysis)
        
        # Save updated analysis
        print(f"\n💾 Saving updated analysis...")
        with open(analysis_path, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        print(f"✓ Saved: {analysis_path}")
    
    # Export selection
    if args.export:
        export_dir = Path(args.export)
        export_selection(analysis, export_dir)
    
    # If no action specified, show help
    if not (args.analyze or args.review or args.export or args.report):
        print("\n💡 Quick start:")
        print(f"  1. Analyze:  python {Path(__file__).name} --metadata {args.metadata} --analyze")
        print(f"  2. Review:   python {Path(__file__).name} --metadata {args.metadata} --review")
        print(f"  3. Export:   python {Path(__file__).name} --metadata {args.metadata} --export output_dir")
        print("\n   Or combine: --analyze --review --export output_dir")


if __name__ == "__main__":
    main()
