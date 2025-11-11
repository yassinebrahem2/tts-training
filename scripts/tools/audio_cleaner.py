import os
import subprocess
from pydub import AudioSegment

# Configuration
INPUT_AUDIO = "data/raw/downloaded_audio.wav"
OUTPUT_DIR = "data/cleaned"
TEST_DIR = "data/test_samples"
TEST_DURATION_MS = 60000  # 60 seconds
USE_POST_FILTER = True  # Set to False for gentler processing

def create_directories():
    """Create necessary directories"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)
    print("✓ Directories created")

def extract_test_sample():
    """Extract a 60-second test sample from the beginning"""
    print("\n📝 Extracting test sample...")
    
    audio = AudioSegment.from_wav(INPUT_AUDIO)
    
    # Extract first 60 seconds
    test_sample = audio[:TEST_DURATION_MS]
    
    test_path = os.path.join(TEST_DIR, "test_sample_original.wav")
    test_sample.export(test_path, format="wav")
    
    print(f"✓ Test sample saved to: {test_path}")
    print(f"  Duration: {len(test_sample) / 1000:.1f} seconds")
    return test_path

def clean_audio(input_path, output_path, use_post_filter=True):
    """Run DeepFilterNet on audio file"""
    print(f"\n🧹 Cleaning audio with DeepFilterNet (post-filter={use_post_filter})...")
    
    try:
        # Get the directory for output
        output_dir = os.path.dirname(output_path)
        
        cmd = ["deepFilter", input_path, "--output-dir", output_dir]
        if use_post_filter:
            cmd.append("--pf")
        
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        
        # DeepFilterNet adds suffix, need to find and rename
        input_name = os.path.basename(input_path)
        name_without_ext = os.path.splitext(input_name)[0]
        
        # Determine the actual output filename based on post-filter setting
        if use_post_filter:
            default_output = os.path.join(output_dir, f"{name_without_ext}_DeepFilterNet3_pf.wav")
        else:
            default_output = os.path.join(output_dir, f"{name_without_ext}_DeepFilterNet3.wav")
        
        if os.path.exists(default_output):
            # Rename to our desired output path
            if os.path.exists(output_path):
                os.remove(output_path)
            os.rename(default_output, output_path)
            print(f"✓ Cleaned audio saved to: {output_path}")
            return True
        else:
            print(f"✗ Expected output not found: {default_output}")
            print(f"✗ Error output: {result.stderr}")
            return False
            
    except FileNotFoundError:
        print("✗ DeepFilterNet not found. Please install it:")
        print("  pip install deepfilternet")
        return False
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        return False

def main():
    print("=" * 60)
    print("DeepFilterNet Audio Cleaner")
    print("=" * 60)
    
    # Check if input file exists
    if not os.path.exists(INPUT_AUDIO):
        print(f"✗ Error: Input file not found: {INPUT_AUDIO}")
        return
    
    # Create directories
    create_directories()
    
    # Step 1: Extract and clean test sample
    print("\n" + "=" * 60)
    print("STEP 1: Testing on 60-second sample")
    print("=" * 60)
    
    test_original = extract_test_sample()
    test_cleaned = os.path.join(TEST_DIR, "test_sample_cleaned.wav")
    
    # Ensure output directory exists
    os.makedirs(TEST_DIR, exist_ok=True)
    
    success = clean_audio(test_original, test_cleaned, use_post_filter=USE_POST_FILTER)
    
    if not success:
        return
    
    # Pause for user to listen
    print("\n" + "=" * 60)
    print("⏸️  PAUSE AND LISTEN!")
    print("=" * 60)
    print(f"\nOriginal: {test_original}")
    print(f"Cleaned:  {test_cleaned}")
    print("\nListen to both files and compare:")
    print("  1. Are artifacts reduced?")
    print("  2. Does the voice sound the same?")
    print("  3. Is it too muffled or processed?")
    print("\nIf it sounds good, proceed to clean the full 3h audio.")
    print("If not, you can set USE_POST_FILTER = False in the script for gentler processing.")
    
    # Ask user if they want to proceed
    print("\n" + "=" * 60)
    proceed = input("\nProceed with cleaning full 3h audio? (yes/no): ").strip().lower()
    
    if proceed not in ['yes', 'y']:
        print("\n✓ Stopping. Adjust settings if needed and run again.")
        return
    
    # Step 2: Clean full audio
    print("\n" + "=" * 60)
    print("STEP 2: Cleaning full 3h audio")
    print("=" * 60)
    print("⚠️  This may take several minutes...")
    
    full_cleaned = os.path.join(OUTPUT_DIR, "cleaned_audio.wav")
    clean_audio(INPUT_AUDIO, full_cleaned, use_post_filter=USE_POST_FILTER)
    
    print("\n" + "=" * 60)
    print("✓ COMPLETE!")
    print("=" * 60)
    print(f"\nCleaned audio saved to: {full_cleaned}")
    print("You can now proceed with segmentation and training.")

if __name__ == "__main__":
    main()