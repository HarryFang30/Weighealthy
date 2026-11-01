# Use the SAM 3 image model through Transformers

Segmentation runs per View with text prompts, using the `facebook/sam3` image model through Hugging Face Transformers. SAM 3.1 is not used: its checkpoints in `facebook/sam3.1` are built for the official video predictor, have no Transformers integration, and do not load in the image model, and its improvements concern multi-object video tracking, which this project does not need. Food Items are matched across Views by name, so no tracking is required. Using Transformers also keeps SAM 3 and Qwen3.5 on one pinned library.
