# Evaluation of Thread-Safety in Inference

The user requested an evaluation of the `idiap/coqui-ai-TTS` repository based on the thoughts presented in `chats/chatgpt-inference_thread_safe.md` regarding thread-safe concurrent inference.

Based on an audit of the repository, the assessment in the document is **highly accurate**. The current inference architecture is deeply stateful and **not thread-safe** for concurrent execution.

## Key Findings (Why Race Conditions Occur)

1. **Stateful GPT Inference (`TTS/tts/layers/xtts/gpt.py`)**:
   - The autoregressive `GPT` module uses `GPT2InferenceModel` which maintains internal state for the KV cache.
   - When generating speech, `compute_embeddings()` explicitly calls `self.gpt_inference.store_prefix_emb(emb)`. If multiple threads call this concurrently on the same model instance, they will overwrite each other's prefix embeddings and KV caches, leading to corrupted audio or crashes.

2. **Shared Synthesizer State (`TTS/utils/synthesizer.py`)**:
   - The `Synthesizer` instance holds `self.tts_model`, `self.vocoder_model`, and `self.segmenter`.
   - `self.segmenter` is a dictionary of `pysbd.Segmenter` instances. `pysbd` is not guaranteed to be thread-safe when processing multiple texts simultaneously.
   - Inference methods like `self.tts_model.synthesize()` mutate or rely on the internal state of these shared objects.

3. **XTTS Model Statefulness (`TTS/tts/models/xtts.py`)**:
   - The model relies heavily on `self.gpt.init_gpt_for_inference(kv_cache=self.args.kv_cache)` which re-initializes the inference cache globally.
   - The `inference_stream` method uses python generators that yield chunks while relying on the shared `GPT` model state.

4. **TTS API Wrapper (`TTS/api.py`)**:
   - The highest level API `TTS` holds a single `Synthesizer` instance, meaning any web server using `TTS.tts()` concurrently will funnel all requests through the same stateful objects.

## User Review Required

> [!IMPORTANT]
> The evaluation confirms that achieving true multi-threading without locks (mutexes) requires significant refactoring to make the inference pipeline stateless.
> 
> We have two options to proceed:
> 
> **Option A (Quick & Safe - Mutexes):** Add threading locks around `TTS.tts()` or `Synthesizer.tts()` and `Xtts.inference()`. This prevents crashes but eliminates true concurrency (requests will process sequentially).
> 
> **Option B (Full Refactor - Functional API):** Extract the KV cache and prefix embeddings from `GPT2InferenceModel` so they are instantiated *per-request* rather than *per-model*. This matches the 3-6 weeks effort estimate in the document.

## Proposed Changes (If choosing Option B - Stateless Refactor)

If we decide to implement the stateless architecture, the following components would need to change:

### XTTS GPT (`TTS/tts/layers/xtts/gpt.py`)
- [MODIFY] `gpt.py`
  - Remove `self.gpt_inference.store_prefix_emb(emb)` from the model state.
  - Modify `GPT2InferenceModel` to accept `past_key_values` and `prefix_emb` as arguments in the `generate` and `forward` passes instead of storing them as instance variables.
  - Return the updated `past_key_values` from the generator so the request loop owns the state.

### XTTS Model (`TTS/tts/models/xtts.py`)
- [MODIFY] `xtts.py`
  - Refactor `inference` and `inference_stream` to initialize an empty KV cache local variable and pass it to the `GPT` model.
  - Ensure `speaker_manager` (if used) is treated as a read-only dictionary.

### Synthesizer (`TTS/utils/synthesizer.py`)
- [MODIFY] `synthesizer.py`
  - Make `pysbd.Segmenter` instantiation per-request, or use a thread-local storage/pool for segmenters to avoid race conditions.

## Verification Plan

### Automated Tests
- Create a multi-threading stress test script (e.g., `tests/test_concurrent_inference.py`) that fires 10-20 concurrent requests to `TTS.tts()` with different texts and speakers, and verifies that the output audio matches the sequential execution output exactly.

### Manual Verification
- Run a minimal FastAPI server using the modified `TTS` instance and send burst requests to verify it doesn't crash or garble the audio output.
