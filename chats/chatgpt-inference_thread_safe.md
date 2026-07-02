If your goal is **implementing true thread-safe concurrent inference** while preserving the Coqui API and XTTSv2 support, there is currently one obvious starting point:

## 1. [idiap/coqui-ai-TTS](https://github.com/idiap/coqui-ai-TTS?utm_source=chatgpt.com) (recommended)

This is the officially maintained continuation of the original Coqui repository.

Pros:

* Active maintenance since Coqui AI shut down. ([GitHub][1])
* Regular releases (currently in the 0.27.x series).
* Windows/Linux/macOS wheels.
* Active maintainers from the original project.
* Modernized dependencies.
* XTTSv2 support remains intact.
* Bug fixes continue to land. ([GitHub][2])

However:

**It has not fundamentally redesigned inference for concurrent execution.**

Most inference code still follows the original architecture:

```
TTS
 └── Synthesizer
      ├── tokenizer
      ├── language manager
      ├── speaker manager
      ├── model
      └── vocoder
```

These objects are effectively shared mutable state.

---

## Why race conditions still happen

From your previous investigation (NeMo frontend + XTTS), the issues are likely coming from:

* cached phonemizer state
* tokenizer caches
* speaker embedding buffers
* autoregressive KV cache
* mutable model attributes during inference
* PyTorch modules assuming single-thread execution

The maintained fork fixes bugs, but **does not make these components immutable**.

Therefore simply upgrading to the idiap fork will probably **not** eliminate races.

---

## Why it is still the best fork

Compared to the archived repository, it already has:

* dependency cleanup
* CI
* active issue review
* modern PyTorch compatibility
* code refactoring around trainers
* improved packaging

meaning your effort can focus entirely on inference instead of maintenance. ([GitHub][2])

---

# If your objective is true multithreaded inference

I would avoid adding mutexes around synthesis.

Instead I would gradually transform inference into something closer to:

```
forward(
    text_tokens,
    speaker_embedding,
    language_embedding,
    conditioning_latents
)
        ↓
returns audio
```

where every intermediate object becomes local to the call.

That implies:

* no global tokenizer buffers
* no mutable language manager
* immutable speaker embeddings
* no persistent autoregressive cache
* no class members modified during inference
* all tensors allocated per request

Once inference is purely functional,

```
Thread A
      \
       GPU

Thread B
      /
```

becomes feasible because the only shared object is the model weights, which PyTorch already allows to be read concurrently as long as the forward pass itself doesn't mutate module state.

---

# Estimated implementation effort

Based on the XTTS architecture:

| Stage                          | Difficulty |
| ------------------------------ | ---------- |
| Audit mutable state            | Easy       |
| Remove mutable frontend caches | Moderate   |
| Refactor Synthesizer API       | Moderate   |
| Make XTTS forward stateless    | Difficult  |
| Validate CUDA concurrency      | Moderate   |
| Optimize CUDA streams          | Moderate   |

Overall, I would estimate **3–6 weeks** of focused engineering for someone already familiar with the codebase, assuming no architectural changes to XTTS itself.

---

## My recommendation

If you intend to build a production-quality concurrent TTS server, I would:

1. Fork **idiap/coqui-ai-TTS**.
2. Leave training code untouched.
3. Refactor only the inference pipeline.
4. Separate frontend preprocessing (text normalization, G2P, conditioning) from acoustic inference.
5. Expose a stateless inference API.
6. Add a multithreaded stress test (e.g., 100–1000 simultaneous requests) to verify there are no race conditions.

Among existing Coqui-based projects, this fork provides the most practical foundation for implementing thread-safe inference while minimizing the maintenance burden.

[1]: https://github.com/coqui-ai/TTS/discussions/4048?utm_source=chatgpt.com "Is Coqui no longer maintained? · coqui-ai TTS · Discussion #4048 · GitHub"
[2]: https://github.com/idiap/coqui-ai-TTS/pulls?utm_source=chatgpt.com "Pull requests · idiap/coqui-ai-TTS · GitHub"
