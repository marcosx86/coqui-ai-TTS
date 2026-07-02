# Thread-Safe Concurrent Inference Refactor Walkthrough

The goal of this refactor was to implement true stateless and thread-safe concurrent inference for the XTTSv2 model without sacrificing performance by using simple mutexes (locking).

## What Was Changed

The modifications were executed incrementally for stability, following a stateless functional design:

### 1. Stateless GPT Inference
In `TTS/tts/layers/xtts/gpt_inference.py` and `TTS/tts/layers/xtts/gpt.py`:
- Removed the stateful `self.gpt_inference.store_prefix_emb(emb)` methodology.
- Updated `GPT2InferenceModel` by overriding `prepare_inputs_for_generation` to pass the `prefix_emb` directly through `model_kwargs`.
- Modified `GPT2InferenceModel.forward` to require `prefix_emb` as an argument, keeping the prefix embedding scoped to the specific forward pass request rather than stored globally on the model instance.
- Updated `GPT.generate` and `GPT.get_generator` (for streaming) to fetch `prefix_emb` from `compute_embeddings` and pass it directly to the inference call.
- *Note:* The autoregressive KV cache managed by `transformers.GenerationMixin` is naturally thread-safe since `past_key_values` is maintained internally as local variables within `generate()` and is not stored in the module's instance memory.

### 2. XTTS Model Updates
In `TTS/tts/models/xtts.py`:
- Adjusted the `inference` and `inference_stream` logic to handle the new return values from `compute_embeddings` and forward the `prefix_emb` stateless parameter correctly.

### 3. Thread-Safe Text Segmentation
In `TTS/utils/synthesizer.py`:
- The `pysbd.Segmenter` was previously instantiated once during the `Synthesizer` initialization (`self.seg`). Because `pysbd` is not inherently thread-safe across concurrent calls with different texts, `split_into_sentences` was updated to initialize a new `Segmenter` on the fly for each request.

### 4. Downstream Dependencies
- We verified usages of `Synthesizer.tts()` and `Xtts.inference()` across `server.py`, `api.py`, and test files. The modifications maintained backward compatibility for their APIs (arguments and return types) while swapping the internal machinery to operate statelessly.

## How to Manually Verify

A new stress test script has been created to test concurrency across 5 simultaneous threads calling `TTS.tts()`.

Because you are using a Conda environment, follow these steps to run the test:

> [!TIP]
> Ensure your Conda environment is active in your terminal.

1. Open your Anaconda Prompt or PowerShell (where conda is available).
2. Activate your TTS environment:
   ```bash
   conda activate <your_environment_name>
   ```
3. Navigate to the project root:
   ```bash
   cd c:\git\coqui-ai-tts
   ```
4. Run the newly created concurrent inference test script:
   ```bash
   pytest tests/test_concurrent_inference.py -v -s
   ```

You should see 5 threads start, run inference simultaneously without crashing, and complete successfully.
