# Old Scripts Reference

The following old scripts are deprecated but kept for reference. Please use the new scripts in the `scripts/` directory.

## Deprecated Scripts

| Old Script | Status | Replacement |
|-----------|--------|-------------|
| `complete_tts_pipeline.py` | Deprecated | `scripts/prepare_dataset.py` |
| `coqui_finetune.py` | Deprecated | `scripts/train.py` |
| `test_tts_model.py` | Deprecated | `scripts/test.py` |
| `insta_clone.py` | Deprecated | `scripts/clone_voice.py` |
| `use_my_voice.py` | Deprecated | `scripts/clone_voice.py` |
| `voice_sampler_all.py` | Deprecated | `scripts/sample_voices.py --mode all` |
| `voice_sampler_best.py` | Deprecated | `scripts/sample_voices.py --mode best` |
| `fix_metadata.py` | Deprecated | `src.utils.metadata.fix_metadata_format()` |
| `script.py` | Deprecated | Use `scripts/sample_voices.py` or `scripts/clone_voice.py` |

## Why These Were Replaced

1. **Better Organization**: Code is now modular and reusable
2. **Consistent CLI**: All scripts use argparse for better command-line interface
3. **Configuration Management**: JSON configs for easy customization
4. **Cleaner Structure**: Clear separation between source code, scripts, data, and outputs
5. **Better Error Handling**: Improved error messages and validation

## Migration

See `MIGRATION.md` for detailed migration instructions.

