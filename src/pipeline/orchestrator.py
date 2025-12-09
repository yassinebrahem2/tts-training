"""
Pipeline orchestrator for coordinating TTS training workflow stages.
Handles state management and execution flow between pipeline components.
"""

import sys
import json
from pathlib import Path
from typing import Optional, List, Dict, Any

from src.pipeline.download import download_multiple_youtube_audios
from src.pipeline.concatenate import (
    concatenate_audio_chunks,
    cleanup_concatenated_files,
    validate_concatenation_config
)
from src.pipeline.dataset import prepare_dataset
from src.training.finetuner import CoquiFineTuner
from src.utils.audio_verification import verify_dataset_silence, remove_failed_segments
from src.utils.metadata import normalize_metadata
from src.utils.text_filter import score_text_quality
from src.ui.menu import Menu


class PipelineState:
    """Maintains state information about pipeline execution"""
    
    def __init__(self, config_dir: str = "configs"):
        self.config_dir = Path(config_dir)
        self.pipeline_config = self._load_config("pipeline.json")
        self.dataset_config = self._load_config("dataset.json")
        self.training_config = self._load_config("training.json")
        
        # State tracking
        self.audio_files: List[str] = []
        self.audio_source: Optional[str] = None
        self.dataset_prepared: bool = False
        self.checkpoint_path: Optional[Path] = None
    
    def _load_config(self, config_name: str) -> dict:
        """Load configuration file"""
        config_path = self.config_dir / config_name
        if not config_path.exists():
            print(f"❌ Config file not found: {config_path}")
            sys.exit(1)
        
        with open(config_path, 'r') as f:
            return json.load(f)
    
    def reload_configs(self):
        """Reload all configuration files"""
        self.pipeline_config = self._load_config("pipeline.json")
        self.dataset_config = self._load_config("dataset.json")
        self.training_config = self._load_config("training.json")
        print("✅ Configurations reloaded")
    
    @property
    def raw_audio_dir(self) -> Path:
        return Path(self.pipeline_config.get("raw_audio_dir", "data/raw"))
    
    @property
    def dataset_path(self) -> Path:
        return Path(self.pipeline_config["dataset_path"])
    
    @property
    def output_model_dir(self) -> Path:
        return Path(self.pipeline_config["output_model_dir"])


class PipelineOrchestrator:
    """
    Orchestrates TTS training pipeline operations.
    Coordinates between different stages while maintaining separation of concerns.
    """
    
    def __init__(self, state: Optional[PipelineState] = None):
        self.state = state or PipelineState()
    
    def download_from_youtube(self, urls: Optional[List[str]] = None):
        """Download audio from YouTube videos"""
        print("\n" + "=" * 70)
        print("DOWNLOAD AUDIO FROM YOUTUBE")
        print("=" * 70)
        
        # Use provided URLs or config URLs
        youtube_urls = urls or self.state.pipeline_config.get("youtube_urls", [])
        
        if not youtube_urls:
            print("❌ No YouTube URLs provided!")
            print("   Add 'youtube_urls' to configs/pipeline.json or provide URLs")
            return
        
        # Check for placeholder URLs
        placeholder_urls = [
            "https://www.youtube.com/watch?v=YOUR_VIDEO_ID",
            "https://youtu.be/YOUR_VIDEO_ID"
        ]
        if any(url in placeholder_urls for url in youtube_urls):
            print("⚠️  WARNING: Using default/example YouTube URL!")
            if not Menu.ask_yes_no("Continue anyway?", default=False):
                return
        
        print(f"📥 Videos to process: {len(youtube_urls)}")
        
        # Download
        audio_files = download_multiple_youtube_audios(
            youtube_urls,
            str(self.state.raw_audio_dir)
        )
        
        if not audio_files:
            print("❌ No audio files were downloaded!")
            return
        
        self.state.audio_files = audio_files
        self.state.audio_source = "youtube"
        
        print(f"\n✅ Downloaded {len(audio_files)} audio file(s)")
        for audio_file in audio_files:
            print(f"   • {audio_file}")
        
        Menu.pause()
    
    def concatenate_audio_files(self):
        """Concatenate pre-downloaded audio files"""
        print("\n" + "=" * 70)
        print("CONCATENATE AUDIO FILES")
        print("=" * 70)
        
        concat_config = self.state.dataset_config.get("audio_concatenation", {})
        
        if not concat_config.get("enabled", False):
            print("⚠️  Audio concatenation is not enabled in dataset.json")
            if Menu.ask_yes_no("Enable it now?", default=True):
                concat_config["enabled"] = True
                # Note: This doesn't persist to file, just in-memory
                print("✅ Enabled (in-memory only, update config file to persist)")
            else:
                print("Cannot proceed without concatenation config")
                return
        
        if not validate_concatenation_config(concat_config):
            print("❌ Invalid concatenation configuration!")
            print("   Please check configs/dataset.json -> audio_concatenation")
            return
        
        print(f"📂 Input directory: {concat_config['input_dir']}")
        print(f"📋 File pattern: {concat_config['file_pattern']}")
        print(f"⏱️  Target chunk duration: {concat_config['target_chunk_duration_minutes']} minutes")
        
        # Run concatenation
        audio_files = concatenate_audio_chunks(
            input_dir=concat_config["input_dir"],
            output_dir=concat_config["temp_output_dir"],
            file_pattern=concat_config.get("file_pattern", "*.mp3"),
            target_duration_minutes=concat_config.get("target_chunk_duration_minutes", 60),
            silence_duration_ms=concat_config.get("silence_between_files_ms", 500),
            sort_order=concat_config.get("sort_order", "filename"),
            max_files_per_chunk=concat_config.get("max_files_per_chunk")
        )
        
        if not audio_files:
            print("❌ No audio chunks were created!")
            return
        
        self.state.audio_files = audio_files
        self.state.audio_source = "files"
        
        print(f"\n✅ Created {len(audio_files)} concatenated chunk(s)")
        for audio_file in audio_files:
            print(f"   • {audio_file}")
        
        Menu.pause()
    
    def download_and_concatenate(self):
        """Download from YouTube AND concatenate audio files"""
        print("\n" + "=" * 70)
        print("DOWNLOAD FROM YOUTUBE + CONCATENATE AUDIO FILES")
        print("=" * 70)
        
        all_audio_files = []
        
        # Step 1: Download from YouTube
        print("\n📥 Step 1: Download from YouTube")
        print("-" * 70)
        
        youtube_urls = self.state.pipeline_config.get("youtube_urls", [])
        
        if youtube_urls:
            # Check for placeholder URLs
            placeholder_urls = [
                "https://www.youtube.com/watch?v=YOUR_VIDEO_ID",
                "https://youtu.be/YOUR_VIDEO_ID"
            ]
            
            has_real_urls = any(url not in placeholder_urls for url in youtube_urls)
            
            if has_real_urls:
                if Menu.ask_yes_no(f"Download {len(youtube_urls)} video(s) from YouTube?", default=True):
                    print(f"📥 Videos to process: {len(youtube_urls)}")
                    
                    youtube_files = download_multiple_youtube_audios(
                        youtube_urls,
                        str(self.state.raw_audio_dir)
                    )
                    
                    if youtube_files:
                        all_audio_files.extend(youtube_files)
                        print(f"✅ Downloaded {len(youtube_files)} file(s)")
                    else:
                        print("⚠️  No files downloaded from YouTube")
                else:
                    print("⏭️  Skipping YouTube download")
            else:
                print("⚠️  No valid YouTube URLs (only placeholders)")
        else:
            print("⚠️  No YouTube URLs configured")
        
        # Step 2: Concatenate audio files
        print("\n🔗 Step 2: Concatenate Audio Files")
        print("-" * 70)
        
        concat_config = self.state.dataset_config.get("audio_concatenation", {})
        
        if concat_config.get("enabled", False):
            if Menu.ask_yes_no("Run audio concatenation?", default=True):
                if validate_concatenation_config(concat_config):
                    print(f"📂 Input directory: {concat_config['input_dir']}")
                    print(f"📋 File pattern: {concat_config['file_pattern']}")
                    
                    concat_files = concatenate_audio_chunks(
                        input_dir=concat_config["input_dir"],
                        output_dir=concat_config["temp_output_dir"],
                        file_pattern=concat_config.get("file_pattern", "*.mp3"),
                        target_duration_minutes=concat_config.get("target_chunk_duration_minutes", 60),
                        silence_duration_ms=concat_config.get("silence_between_files_ms", 500),
                        sort_order=concat_config.get("sort_order", "filename"),
                        max_files_per_chunk=concat_config.get("max_files_per_chunk")
                    )
                    
                    if concat_files:
                        all_audio_files.extend(concat_files)
                        print(f"✅ Created {len(concat_files)} concatenated chunk(s)")
                    else:
                        print("⚠️  No concatenated chunks created")
                else:
                    print("❌ Invalid concatenation configuration!")
            else:
                print("⏭️  Skipping concatenation")
        else:
            print("⚠️  Audio concatenation not enabled in config")
        
        # Summary
        print("\n" + "=" * 70)
        if all_audio_files:
            self.state.audio_files = all_audio_files
            self.state.audio_source = "mixed"
            
            print(f"✅ Total audio files ready: {len(all_audio_files)}")
            for audio_file in all_audio_files:
                print(f"   • {Path(audio_file).name}")
        else:
            print("❌ No audio files collected!")
            print("   Check your YouTube URLs and concatenation config")
        
        print("=" * 70)
        Menu.pause()
    
    def curate_text_dataset(self):
        """Interactive text quality filtering and curation"""
        print("\n" + "=" * 70)
        print("TEXT DATASET CURATION")
        print("=" * 70)
        
        # Get metadata file path from config or ask user
        print("\n📂 Locate metadata file to curate")
        
        # Check common locations
        common_paths = [
            Path("data/raw/matthew_dataset/dataset_metadata.csv"),
            self.state.raw_audio_dir / "dataset_metadata.csv",
        ]
        
        metadata_path = None
        for path in common_paths:
            if path.exists():
                print(f"✓ Found: {path}")
                if Menu.ask_yes_no(f"Use this metadata file?", default=True):
                    metadata_path = path
                    break
        
        if not metadata_path:
            # Manual input
            path_input = input("Enter path to metadata.csv: ").strip()
            metadata_path = Path(path_input)
            
            if not metadata_path.exists():
                print(f"❌ File not found: {metadata_path}")
                Menu.pause()
                return
        
        # Determine output paths
        analysis_path = metadata_path.parent / "text_quality_analysis.json"
        
        # Check if analysis exists
        if analysis_path.exists():
            print(f"\n✓ Found existing analysis: {analysis_path}")
            if Menu.ask_yes_no("Load existing analysis?", default=True):
                print("📂 Loading analysis...")
                with open(analysis_path, 'r', encoding='utf-8') as f:
                    analysis = json.load(f)
                print(f"✓ Loaded analysis for {analysis['total_entries']} entries")
            else:
                analysis = self._analyze_text_dataset(metadata_path, analysis_path)
        else:
            analysis = self._analyze_text_dataset(metadata_path, analysis_path)
        
        # Show summary
        self._show_curation_summary(analysis)
        
        # Interactive review
        if Menu.ask_yes_no("\nStart interactive review?", default=True):
            self._interactive_text_review(analysis)
            
            # Save updated analysis
            print("\n💾 Saving updated analysis...")
            with open(analysis_path, 'w', encoding='utf-8') as f:
                json.dump(analysis, f, indent=2, ensure_ascii=False)
            print(f"✓ Saved: {analysis_path}")
        
        # Export selection
        if Menu.ask_yes_no("\nExport selected entries?", default=True):
            output_dir = metadata_path.parent / "curated"
            self._export_text_selection(analysis, output_dir)
        
        Menu.pause()
    
    def _analyze_text_dataset(self, metadata_path: Path, output_path: Path) -> Dict:
        """Analyze text quality in metadata file"""
        import csv
        from tqdm import tqdm
        
        print("\n🔍 Analyzing text quality...")
        
        # Load metadata
        entries = []
        with open(metadata_path, 'r', encoding='utf-8') as f:
            first_line = f.readline()
            f.seek(0)
            delimiter = '|' if '|' in first_line else ','
            
            reader = csv.reader(f, delimiter=delimiter)
            for row in reader:
                if len(row) >= 2:
                    entries.append({"file": row[0], "text": row[1]})
        
        print(f"✓ Loaded {len(entries)} entries")
        
        # Check if auto-exclude is enabled
        config = self.state.dataset_config.get("text_filtering", {})
        auto_exclude_forbidden = config.get("auto_exclude_forbidden", False)
        auto_exclude_zero = config.get("auto_exclude_zero_score", False)
        
        if auto_exclude_forbidden:
            print("⚠️  Auto-exclude forbidden words: ENABLED")
        if auto_exclude_zero:
            print("⚠️  Auto-exclude zero-score entries: ENABLED")
        
        # Analyze each entry
        results = {}
        auto_excluded_forbidden = 0
        auto_excluded_zero_score = 0
        
        for entry in tqdm(entries, desc="Processing", unit="text"):
            file = entry["file"]
            text = entry["text"]
            
            score_result = score_text_quality(text, verbose=True)
            
            # Check if has forbidden words
            has_forbidden = any(flag.startswith("forbidden:") for flag in score_result["flags"])
            is_zero_score = score_result["score"] == 0.0
            
            # Determine if auto-excluded
            selected = score_result["passed"]
            if auto_exclude_forbidden and has_forbidden:
                selected = False
                auto_excluded_forbidden += 1
            elif auto_exclude_zero and is_zero_score:
                selected = False
                auto_excluded_zero_score += 1
            
            results[file] = {
                "text": text,
                "score": score_result["score"],
                "passed": score_result["passed"],
                "flags": score_result["flags"],
                "selected": selected,
                "details": score_result.get("details", {}),
                "notes": ""
            }
        
        # Calculate stats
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
            "auto_excluded_forbidden": auto_excluded_forbidden,
            "auto_excluded_zero_score": auto_excluded_zero_score,
            "results": results
        }
        
        # Save
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Analysis saved: {output_path}")
        
        if auto_excluded_forbidden > 0:
            print(f"🚫 Auto-excluded {auto_excluded_forbidden} entries with forbidden words")
        if auto_excluded_zero_score > 0:
            print(f"🚫 Auto-excluded {auto_excluded_zero_score} entries with zero score")
        
        return analysis
    
    def _show_curation_summary(self, analysis: Dict):
        """Display curation summary"""
        print("\n" + "=" * 70)
        print("QUALITY SUMMARY")
        print("=" * 70)
        print(f"Total entries:  {analysis['total_entries']}")
        print(f"Passed:         {analysis['passed']} ({analysis['pass_rate']}%)")
        print(f"Failed:         {analysis['failed']}")
        print(f"Average score:  {analysis['avg_score']}")
        
        # Show worst examples
        results = analysis["results"]
        failed_entries = [(f, r) for f, r in results.items() if not r["passed"]]
        
        if failed_entries:
            failed_entries.sort(key=lambda x: x[1]["score"])
            print(f"\n❌ Failed Entries (worst {min(5, len(failed_entries))}):\n")
            
            for file, result in failed_entries[:5]:
                text = result["text"]
                score = result["score"]
                flags = result["flags"]
                
                print(f"[{score:.2f}] {file}")
                print(f"   Text: {text[:70]}{'...' if len(text) > 70 else ''}")
                print(f"   Flags: {', '.join(flags)}")
                print()
        print("=" * 70)
    
    def _interactive_text_review(self, analysis: Dict):
        """Interactive review of text entries"""
        results = analysis["results"]
        
        # Filter out auto-excluded entries (forbidden words OR zero score with selected=False)
        reviewable = {k: v for k, v in results.items() 
                      if not (v.get("selected") == False and 
                             (any(flag.startswith("forbidden:") for flag in v.get("flags", [])) or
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
        
        # Sort by score (lowest first)
        entries.sort(key=lambda x: x[1]["score"])
        
        print("\n" + "=" * 70)
        print("INTERACTIVE REVIEW")
        print("=" * 70)
        print("Commands: (k)eep, (r)emove, (s)kip, (q)uit")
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
            else:
                print("Invalid command. Use k/r/s/q")
        
        print(f"\n✓ Review complete. {changes_made} changes made.")
    
    def _export_text_selection(self, analysis: Dict, output_dir: Path):
        """Export selected entries to new metadata"""
        import csv
        
        results = analysis["results"]
        selected = [(f, r) for f, r in results.items() if r["selected"]]
        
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
        
        # Save selection info
        selection_json = output_dir / "selection_info.json"
        selection_data = {
            "total_entries": len(results),
            "selected_entries": len(selected),
            "selection_rate": round(len(selected) / len(results) * 100, 1),
            "files": [f for f, _ in selected]
        }
        
        with open(selection_json, 'w', encoding='utf-8') as f:
            json.dump(selection_data, f, indent=2)
        
        print(f"\n✅ Export complete: {output_dir}")
        print(f"   Selected: {len(selected)} / {len(results)} entries")
        print(f"   Selection rate: {selection_data['selection_rate']}%")
    
    def prepare_dataset_interactive(self):
        """Prepare dataset from audio files with user interaction"""
        print("\n" + "=" * 70)
        print("PREPARE DATASET")
        print("=" * 70)
        
        # Check if audio files are available
        if not self.state.audio_files:
            print("⚠️  No audio files loaded in current session")
            
            # Try to find existing audio files
            if self.state.audio_source == "youtube" or not self.state.audio_source:
                if self.state.raw_audio_dir.exists():
                    found_files = list(self.state.raw_audio_dir.glob("*.wav"))
                    if found_files:
                        print(f"✓ Found {len(found_files)} audio files in {self.state.raw_audio_dir}")
                        if Menu.ask_yes_no("Use these files?", default=True):
                            self.state.audio_files = [str(f) for f in found_files]
            
            if not self.state.audio_files:
                print("❌ No audio files available!")
                print("   Please download or concatenate audio first")
                Menu.pause()
                return
        
        dataset_path = self.state.dataset_path
        
        # Check if dataset exists
        should_prepare = True
        if dataset_path.exists():
            metadata_file = dataset_path / "metadata.csv"
            wavs_dir = dataset_path / "wavs"
            
            if metadata_file.exists() and wavs_dir.exists():
                audio_count = len(list(wavs_dir.glob("*.wav")))
                print(f"✓ Dataset already exists: {dataset_path}")
                print(f"  Files: {audio_count} audio files")
                
                should_prepare = Menu.ask_yes_no("Reprocess dataset?", default=False)
                
                if should_prepare:
                    print("🗑️  Removing old dataset...")
                    import shutil
                    shutil.rmtree(dataset_path)
        
        if not should_prepare:
            print("Skipping dataset preparation...")
            self.state.dataset_prepared = True
            Menu.pause()
            return
        
        # Prepare dataset
        self._prepare_dataset_batch(self.state.audio_files, dataset_path)
        
        # Verify and clean dataset
        self._verify_and_clean_dataset(dataset_path)
        
        # Normalize metadata
        self._normalize_metadata(dataset_path)
        
        self.state.dataset_prepared = True
        Menu.pause()
    
    def _prepare_dataset_batch(self, audio_files: List[str], dataset_path: Path):
        """Prepare dataset from multiple audio files"""
        print(f"\n📊 Processing {len(audio_files)} audio file(s)")
        print(f"   Output directory: {dataset_path}")
        
        dataset_path.mkdir(parents=True, exist_ok=True)
        
        all_segments = []
        segment_offset = 0
        
        for idx, audio_file in enumerate(audio_files, 1):
            print(f"\n{'='*70}")
            print(f"Processing audio {idx}/{len(audio_files)}: {Path(audio_file).name}")
            print(f"{'='*70}")
            
            try:
                # Create temporary dataset for this audio file
                temp_dataset_dir = dataset_path / f"temp_{idx}"
                
                # Unpack config parameters
                config = self.state.dataset_config
                punct_thresholds = config.get("punctuation_split_thresholds", {})
                
                prepare_dataset(
                    input_audio_file=str(audio_file),
                    dataset_dir=str(temp_dataset_dir),
                    period_min_length_ms=punct_thresholds["period_min_length_ms"],
                    semicolon_min_length_ms=punct_thresholds["semicolon_min_length_ms"],
                    comma_max_length_ms=punct_thresholds["comma_max_length_ms"],
                    target_phrase_length_ms=config["target_phrase_length_ms"],
                    target_tolerance_ms=config["target_tolerance_ms"],
                    whisper_model_size=config.get("whisper_model_size", "base"),
                    demo_mode=config.get("demo_mode", False),
                    demo_length_minutes=config.get("demo_length_minutes", 20),
                    min_phrase_length_ms=config.get("min_phrase_length_ms", 1500),
                    max_phrase_length_ms=config.get("max_phrase_length_ms", 12000),
                    min_pause_for_split_sec=config.get("min_pause_for_split_sec", 0.3),
                    start_padding_ms=config.get("start_padding_ms", 50),
                    end_padding_ms=config.get("end_padding_ms", 50),
                    silence_thresh_db=config.get("silence_thresh_db", -40),
                    min_silence_len_ms=config.get("min_silence_len_ms", 50),
                    transcription_engine=config.get("transcription_engine", "whisperx"),
                    whisperx_language=config.get("whisperx", {}).get("language", "en"),
                    whisperx_alignment_mode=config.get("whisperx", {}).get("alignment_mode", "word"),
                    whisperx_compute_type=config.get("whisperx", {}).get("compute_type", "auto")
                )
                
                # Merge segments
                segment_offset = self._merge_temp_dataset(
                    temp_dataset_dir,
                    dataset_path,
                    segment_offset,
                    all_segments
                )
                
                print(f"✅ Processed: {segment_offset} total segments")
                
            except Exception as e:
                print(f"\n❌ Failed to process {audio_file}: {e}")
                import traceback
                traceback.print_exc()
                
                if idx < len(audio_files):
                    if not Menu.ask_yes_no("Continue with remaining files?", default=True):
                        break
        
        # Write combined metadata
        print(f"\n📝 Writing combined metadata...")
        metadata_file = dataset_path / "metadata.csv"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            for filename, text in all_segments:
                f.write(f"{filename}|{text}|{text}\n")
        
        print(f"✅ Dataset preparation complete!")
        print(f"   Total segments: {len(all_segments)}")
    
    def _merge_temp_dataset(
        self,
        temp_dir: Path,
        dest_dir: Path,
        offset: int,
        segments: List
    ) -> int:
        """Merge temporary dataset into main dataset"""
        import csv
        import shutil
        
        temp_metadata = temp_dir / "metadata.csv"
        if not temp_metadata.exists():
            return offset
        
        wavs_dest = dest_dir / "wavs"
        wavs_dest.mkdir(exist_ok=True)
        
        copied_count = 0
        with open(temp_metadata, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='|')
            for idx, row in enumerate(reader):
                if len(row) >= 2:
                    filename_without_ext = row[0]
                    text = row[1]
                    
                    new_num = offset + idx
                    new_filename = f"wavs/{new_num:05d}.wav"
                    
                    segments.append((new_filename, text))
                    
                    old_wav = temp_dir / "wavs" / f"{filename_without_ext}.wav"
                    new_wav = dest_dir / new_filename
                    
                    if old_wav.exists():
                        shutil.copy2(old_wav, new_wav)
                        copied_count += 1
        
        # Clean up temp directory
        shutil.rmtree(temp_dir)
        
        return offset + copied_count
    
    def _verify_and_clean_dataset(self, dataset_path: Path):
        """Verify dataset quality and optionally remove failed segments"""
        print("\n" + "=" * 70)
        print("VERIFYING DATASET QUALITY")
        print("=" * 70)
        
        config = self.state.dataset_config
        verification_stats = verify_dataset_silence(
            dataset_dir=dataset_path,
            silence_thresh_db=config.get("silence_thresh_db", -60),
            min_silence_len_ms=config.get("min_silence_len_ms", 20),
            min_expected_silence_ms=50
        )
        
        print(f"\n📊 Verification Results:")
        print(f"   Total files: {verification_stats['checked_files']}")
        print(f"   Passed: {verification_stats['passed']}")
        print(f"   Failed: {verification_stats['failed']}")
        print(f"   Pass rate: {verification_stats['pass_rate']:.1f}%")
        
        if verification_stats['failed'] > 0:
            failures = [r for r in verification_stats['results'] if not r['meets_minimum']]
            print(f"\n⚠️  Found {len(failures)} segments with issues")
            
            # Show examples
            for result in failures[:3]:
                issues = ", ".join(result.get("issues", []))
                print(f"   • {result['file']}: {issues}")
            
            if Menu.ask_yes_no("Remove failed segments?", default=True):
                result = remove_failed_segments(
                    dataset_dir=dataset_path,
                    verification_results=verification_stats,
                    dry_run=False
                )
                
                if not result.get("error"):
                    print(f"✅ Removed {result['removed_count']} files")
        else:
            print("\n✅ All segments passed verification!")
    
    def _normalize_metadata(self, dataset_path: Path):
        """Normalize text in metadata for training"""
        print("\n" + "=" * 70)
        print("NORMALIZING TEXT FOR TRAINING")
        print("=" * 70)
        
        result = normalize_metadata(dataset_path, verbose=False)
        
        if result.get("error"):
            print(f"⚠️  Warning: Normalization failed: {result['error']}")
        else:
            print(f"✅ Normalized {result['normalized_lines']} entries")
            if result['errors'] > 0:
                print(f"   ⚠️  {result['errors']} entries had errors")
    
    def train_model(self, resume: bool = False):
        """Train or resume training"""
        print("\n" + "=" * 70)
        print("TRAIN MODEL")
        print("=" * 70)
        
        # Validate dataset exists
        if not self.state.dataset_path.exists():
            print(f"❌ Dataset not found: {self.state.dataset_path}")
            print("   Please prepare dataset first")
            Menu.pause()
            return
        
        # Create finetuner
        config = self.state.training_config
        layer_control = config.get("layer_control", {})
        
        finetuner = CoquiFineTuner(
            dataset_path=str(self.state.dataset_path),
            output_dir=str(self.state.output_model_dir),
            pretrained_model=config["pretrained_model"],
            freeze_encoder=layer_control.get("freeze_encoder", False),
            freeze_DP=layer_control.get("freeze_DP", False),
            freeze_PE=layer_control.get("freeze_PE", False),
            freeze_flow_decoder=layer_control.get("freeze_flow_decoder", False),
            freeze_waveform_decoder=layer_control.get("freeze_waveform_decoder", False),
            reinit_DP=layer_control.get("reinit_DP", False),
            reinit_text_encoder=layer_control.get("reinit_text_encoder", False)
        )
        
        # Validate dataset
        print("\n🔍 Validating dataset...")
        try:
            num_audio, num_metadata = finetuner.validate_dataset()
            print(f"✅ Dataset valid: {num_audio} audio files, {num_metadata} metadata entries")
        except Exception as e:
            print(f"❌ Dataset validation failed: {e}")
            Menu.pause()
            return
        
        # Download pretrained model
        print(f"\n📥 Loading pretrained model: {config['pretrained_model']}")
        pretrained_model_path, pretrained_config_path = finetuner.download_pretrained_model()
        
        # Handle resume vs fresh training
        checkpoint_path = self._find_latest_checkpoint() if resume else None
        
        if checkpoint_path:
            self._resume_training(finetuner, checkpoint_path, pretrained_model_path, config)
        else:
            if resume:
                print("⚠️  No checkpoint found, starting fresh training")
            self._start_fresh_training(finetuner, pretrained_model_path, pretrained_config_path, config)
        
        # Test model
        if Menu.ask_yes_no("\nGenerate test audio?", default=True):
            finetuner.test_model()
        
        Menu.pause()
    
    def _find_latest_checkpoint(self) -> Optional[Path]:
        """Find the latest valid checkpoint"""
        output_dir = self.state.output_model_dir
        
        if not output_dir.exists():
            return None
        
        training_dirs = []
        for subdir in output_dir.iterdir():
            if subdir.is_dir() and list(subdir.glob("checkpoint_*.pth")):
                training_dirs.append(subdir)
        
        if not training_dirs:
            return None
        
        latest_dir = max(training_dirs, key=lambda p: p.stat().st_mtime)
        
        # Find valid checkpoints
        valid_checkpoints = []
        for ckpt in latest_dir.glob("checkpoint_*.pth"):
            try:
                if ckpt.name.count('.') == 1:
                    int(ckpt.stem.split('_')[1])
                    valid_checkpoints.append(ckpt)
            except (ValueError, IndexError):
                continue
        
        if not valid_checkpoints:
            return None
        
        # Sort and prefer second-to-last
        checkpoints = sorted(valid_checkpoints, key=lambda p: int(p.stem.split('_')[1]))
        
        if len(checkpoints) > 1:
            print("💡 Using second-to-last checkpoint (safety measure)")
            return checkpoints[-2]
        
        return checkpoints[0]
    
    def _resume_training(
        self,
        finetuner: CoquiFineTuner,
        checkpoint_path: Path,
        pretrained_model_path: str,
        config: dict
    ):
        """Resume training from checkpoint"""
        print(f"\n🔄 Resuming from checkpoint: {checkpoint_path.name}")
        
        training_dir = checkpoint_path.parent
        config_path = training_dir / "config.json"
        
        if not config_path.exists():
            print("❌ Config not found, cannot resume")
            return
        
        print(f"✓ Using config: {config_path}")
        
        finetuner.start_training(
            config_path=str(config_path),
            pretrained_model_path=pretrained_model_path,
            gpu_id=config["gpu_id"],
            continue_from_checkpoint=str(checkpoint_path)
        )
    
    def _start_fresh_training(
        self,
        finetuner: CoquiFineTuner,
        pretrained_model_path: str,
        pretrained_config_path: str,
        config: dict
    ):
        """Start fresh training"""
        print("\n🆕 Starting fresh training...")
        
        config_path = finetuner.create_config(
            pretrained_config_path,
            batch_size=config["batch_size"],
            num_epochs=config["num_epochs"],
            lr=config["learning_rate"]
        )
        
        if config.get("preprocess_audio", True):
            if Menu.ask_yes_no("Preprocess audio?", default=False):
                finetuner.preprocess_audio()
        
        finetuner.start_training(
            config_path=str(config_path),
            pretrained_model_path=pretrained_model_path,
            gpu_id=config["gpu_id"]
        )
    
    def run_full_pipeline(self):
        """Run the complete sequential pipeline"""
        print("\n" + "=" * 70)
        print("RUNNING FULL PIPELINE")
        print("=" * 70)
        print("\nThis will run: Download/Concatenate → Prepare → Train")
        
        if not Menu.ask_yes_no("Continue?", default=True):
            return
        
        # Step 1: Audio acquisition
        audio_source = self.state.pipeline_config.get("audio_source", "youtube")
        
        if audio_source == "youtube":
            self.download_from_youtube()
        else:
            self.concatenate_audio_files()
        
        if not self.state.audio_files:
            print("❌ No audio files available, stopping pipeline")
            Menu.pause()
            return
        
        # Step 2: Dataset preparation
        self.prepare_dataset_interactive()
        
        if not self.state.dataset_prepared:
            print("❌ Dataset not prepared, stopping pipeline")
            Menu.pause()
            return
        
        # Step 3: Training
        self.train_model(resume=False)
        
        print("\n" + "=" * 70)
        print("✅ FULL PIPELINE COMPLETE!")
        print("=" * 70)
        Menu.pause()
