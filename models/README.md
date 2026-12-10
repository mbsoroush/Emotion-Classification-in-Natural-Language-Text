# Models folder

The fine-tuned models are not stored in git (the large one is about 1.3 GB, and the base models have their own licenses).
Put the files written by the training notebook (`artifacts/`) here:

```
models/
  fabert/            config.json, model.safetensors, tokenizer.json, ...   (fast mode)
  tooka_large/       config.json, model.safetensors, tokenizer.json, ...   (needed for accurate mode only)
  test_metrics.json  optional: the measured test results, shown by the web page and /model-info
```

Without `tooka_large/` the server still starts and offers the fast mode only.
Alternatively download the folders from the Hugging Face Hub with `python scripts/download_models.py --help`.
