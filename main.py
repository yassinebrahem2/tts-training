#!/usr/bin/env python3
"""
Main TTS Training Pipeline
Provides menu-driven interface for TTS training workflow
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.ui.menu import Menu, MenuOption
from src.pipeline.orchestrator import PipelineOrchestrator, PipelineState

def build_main_menu(orchestrator: PipelineOrchestrator) -> Menu:
    """Build the main menu structure"""
    
    # Data Pipeline submenu
    data_menu = Menu(
        title="DATA PIPELINE",
        options=[
            MenuOption(
                key="1",
                label="Download from YouTube",
                description="Download audio from YouTube videos",
                action=orchestrator.download_from_youtube
            ),
            MenuOption(
                key="2",
                label="Concatenate Audio Files",
                description="Combine pre-downloaded audio files",
                action=orchestrator.concatenate_audio_files
            ),
            MenuOption(
                key="3",
                label="Download + Concatenate",
                description="Download from YouTube AND concatenate audio files",
                action=orchestrator.download_and_concatenate
            ),
            MenuOption(
                key="4",
                label="Filter/Curate Text Dataset",
                description="Review and filter text quality (remove troll entries)",
                action=orchestrator.curate_text_dataset
            ),
            MenuOption(
                key="5",
                label="Prepare Dataset",
                description="Process audio into training dataset",
                action=orchestrator.prepare_dataset_interactive
            ),
        ],
        show_back=True,
        show_exit=True
    )
    
    # Training submenu
    training_menu = Menu(
        title="TRAINING",
        options=[
            MenuOption(
                key="1",
                label="Start Fresh Training",
                description="Begin new training from pretrained model",
                action=lambda: orchestrator.train_model(resume=False)
            ),
            MenuOption(
                key="2",
                label="Resume Training",
                description="Continue from latest checkpoint",
                action=lambda: orchestrator.train_model(resume=True)
            ),
        ],
        show_back=True,
        show_exit=True
    )
    
    # Main menu
    main_menu = Menu(
        title="🎤 TTS TRAINING PIPELINE",
        options=[
            MenuOption(
                key="1",
                label="Data Pipeline",
                description="Download, concatenate, and prepare dataset",
                submenu=data_menu
            ),
            MenuOption(
                key="2",
                label="Training",
                description="Train or resume model training",
                submenu=training_menu
            ),
            MenuOption(
                key="3",
                label="Run Full Pipeline",
                description="Execute complete workflow: audio → dataset → train",
                action=orchestrator.run_full_pipeline
            ),
            MenuOption(
                key="4",
                label="Reload Configurations",
                description="Reload config files from disk",
                action=lambda: (orchestrator.state.reload_configs(), Menu.pause())
            ),
        ],
        show_back=False,
        show_exit=True
    )
    
    return main_menu


def run_legacy_pipeline(args, orchestrator: PipelineOrchestrator):
    """
    Run the legacy sequential pipeline with CLI arguments.
    Maintains backward compatibility with existing scripts.
    """
    print("=" * 70)
    print("🎤 TTS TRAINING PIPELINE (Legacy Mode)")
    print("=" * 70)
    print("\n📋 Loading configurations...")
    
    state = orchestrator.state
    print("✅ Configurations loaded")
    
    # Get YouTube URLs from args or config
    youtube_urls = None
    if args.urls:
        youtube_urls = args.urls
    elif args.url:
        youtube_urls = [args.url]
    
    # Step 1: Audio acquisition
    if not args.skip_download and not args.skip_concatenate:
        audio_source = state.pipeline_config.get("audio_source", "youtube")
        
        if audio_source == "youtube":
            if youtube_urls:
                orchestrator.download_from_youtube(urls=youtube_urls)
            else:
                orchestrator.download_from_youtube()
        else:
            orchestrator.concatenate_audio_files()
    
    # Step 2: Dataset preparation
    if not args.skip_prepare:
        orchestrator.prepare_dataset_interactive()
    
    # Step 3: Training
    if not args.skip_train:
        # Check for auto-resume setting
        auto_resume = state.pipeline_config.get("auto_resume_training", False)
        orchestrator.train_model(resume=auto_resume)
    
    print("\n" + "=" * 70)
    print("✅ PIPELINE COMPLETE!")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="TTS Training Pipeline - Menu-driven or CLI mode"
    )
    parser.add_argument(
        "--url",
        type=str,
        help="YouTube URL (legacy mode, overrides config)"
    )
    parser.add_argument(
        "--urls",
        nargs="+",
        type=str,
        help="Multiple YouTube URLs (legacy mode)"
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download step (legacy mode)"
    )
    parser.add_argument(
        "--skip-concatenate",
        action="store_true",
        help="Skip concatenation step (legacy mode)"
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip dataset preparation (legacy mode)"
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training step (legacy mode)"
    )
    
    args = parser.parse_args()
    
    # Initialize orchestrator
    state = PipelineState()
    orchestrator = PipelineOrchestrator(state)
    
    # Determine mode: CLI arguments trigger legacy mode
    legacy_mode = any([
        args.url,
        args.urls,
        args.skip_download,
        args.skip_concatenate,
        args.skip_prepare,
        args.skip_train
    ])
    
    if legacy_mode:
        # Run legacy sequential pipeline
        run_legacy_pipeline(args, orchestrator)
    else:
        # Run interactive menu
        main_menu = build_main_menu(orchestrator)
        main_menu.run()


if __name__ == "__main__":
    main()
