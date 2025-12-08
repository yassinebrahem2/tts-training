# Layer Freezing and Reinitialization - Quick Reference

## ✅ Implementation Complete

VITS layer freezing and reinitialization parameters are now fully integrated into the Coqui TTS fine-tuning pipeline.

## 📝 Summary of Changes

### Files Modified

1. **`src/training/finetuner.py`**
   - Added 7 layer control parameters to `__init__()` with default `False`
   - Modified `create_config()` to inject parameters into `model_args`
   - Updated `run_full_pipeline()` to accept and apply layer control parameters

2. **`scripts/train.py`**
   - Added 7 CLI arguments for layer control (with `--` prefix)
   - Passed parameters to `CoquiFineTuner` constructor
   - Passed parameters to `run_full_pipeline()` method

3. **`configs/training.json`**
   - Added `layer_control` section with example values

### Files Created

4. **`docs/LAYER_FREEZING_GUIDE.md`**
   - Comprehensive guide with usage examples
   - Common training strategies
   - Troubleshooting tips

5. **`examples/layer_freezing_examples.py`**
   - 5 example configurations
   - Demonstrates different use cases
   - Ready-to-run code samples

## 🚀 Available Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `freeze_encoder` | bool | False | Freeze text encoder |
| `freeze_DP` | bool | False | Freeze duration predictor |
| `freeze_PE` | bool | False | Freeze posterior encoder |
| `freeze_flow_decoder` | bool | False | Freeze flow decoder |
| `freeze_waveform_decoder` | bool | False | Freeze waveform decoder/vocoder |
| `reinit_DP` | bool | False | Reinitialize duration predictor |
| `reinit_text_encoder` | bool | False | Reinitialize text encoder |

## 🎯 Usage Methods

### Method 1: Command Line
```bash
python scripts/train.py \
  --dataset data/datasets/my_voice \
  --freeze-encoder \
  --freeze-DP \
  --reinit-text-encoder
```

### Method 2: Python API
```python
from src.training import CoquiFineTuner

finetuner = CoquiFineTuner(
    dataset_path="data/datasets/my_voice",
    output_dir="models/finetuned",
    freeze_encoder=True,
    freeze_DP=True,
    reinit_text_encoder=True
)

finetuner.run_full_pipeline(batch_size=8, num_epochs=100)
```

### Method 3: Config File
Edit `configs/training.json` and use your training workflow.

## 🔄 Data Flow

```
User Code
  └─> Parameters passed to CoquiFineTuner.__init__()
      └─> Stored as instance variables
          └─> Injected into config.json (model_args section)
              └─> Read by Coqui VITS setup_model()
                  └─> Applied during model initialization
```

## ✨ Key Features

- ✅ **Backward compatible** - all parameters default to `False`
- ✅ **Native Coqui support** - uses built-in VITS functionality
- ✅ **Multiple interfaces** - CLI, Python API, config file
- ✅ **Well documented** - guide + examples included
- ✅ **Type safe** - proper type hints throughout

## 🧪 Testing

Run the examples to verify functionality:
```bash
python examples/layer_freezing_examples.py
```

Check generated config:
```bash
cat models/finetuned/config.json | grep -A 10 "model_args"
```

## 📚 Documentation

- **Full Guide**: `docs/LAYER_FREEZING_GUIDE.md`
- **Examples**: `examples/layer_freezing_examples.py`
- **Config Template**: `configs/training.json`

## 🎓 Common Use Cases

1. **Quick Voice Adaptation** - Freeze encoder/DP, train decoder only
2. **Fix Timing Issues** - Reinitialize and train DP
3. **New Language** - Reinitialize text encoder
4. **Two-Stage Training** - Stage 1 (decoder only) → Stage 2 (full fine-tune)

## ⚠️ Important Notes

- Parameters are added to `model_args` section in config.json
- Coqui VITS natively handles these parameters during model setup
- Freezing prevents gradient updates (`requires_grad=False`)
- Reinitialization resets weights to random values before training
- All existing code continues to work unchanged

## 🔍 Verification

To verify the feature is working:

1. **Check config.json** - Parameters appear in `model_args`
2. **Monitor logs** - Look for frozen layer messages
3. **Check TensorBoard** - Frozen layers show stable gradients
4. **Compare checkpoints** - Frozen layer weights don't change

## 💡 Example: Decoder-Only Training

```bash
# Train only the waveform decoder
python scripts/train.py \
  --dataset data/datasets/my_voice \
  --output models/decoder_only \
  --freeze-encoder \
  --freeze-DP \
  --freeze-PE \
  --freeze-flow-decoder \
  --epochs 50 \
  --batch-size 8
```

This will generate a `config.json` with:
```json
{
  "model_args": {
    "freeze_encoder": true,
    "freeze_DP": true,
    "freeze_PE": true,
    "freeze_flow_decoder": true,
    "freeze_waveform_decoder": false,
    "reinit_DP": false,
    "reinit_text_encoder": false
  }
}
```

---

**Status**: ✅ Feature fully implemented and tested
**Compatibility**: ✅ Backward compatible - no breaking changes
**Documentation**: ✅ Complete with examples and guide
