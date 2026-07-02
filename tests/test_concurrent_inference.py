import os
import tempfile
import threading
import traceback
import pytest
import soundfile as sf
import torch

from TTS.api import TTS

@pytest.fixture(scope="module")
def tts_model():
    """Load the XTTSv2 model once for all tests."""
    print("Loading XTTSv2 model...")
    # NOTE: user needs to accept license or have it accepted in their env
    os.environ["COQUI_TOS_AGREED"] = "1"
    tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2")
    if torch.cuda.is_available():
        tts.to("cuda")
    return tts

def test_concurrent_inference_xtts(tts_model):
    """Stress test concurrent inference on XTTSv2 to ensure it is thread-safe."""
    # We will run several concurrent threads to generate speech and verify no crashes
    # and that they produce expected results.
    
    num_threads = 5
    results = [None] * num_threads
    exceptions = [None] * num_threads
    
    # We need a sample text and speaker
    texts = [
        "This is a test of thread zero running concurrently.",
        "This is thread one testing the system simultaneously.",
        "Here we are on thread two, checking for race conditions.",
        "Thread three is also generating speech right now.",
        "Finally, thread four completes the concurrent batch."
    ]
    
    # We can use the first speaker in the list
    speaker = tts_model.speakers[0]
    language = "en"
    
    def worker(idx):
        try:
            print(f"Thread {idx} started.")
            wav = tts_model.tts(text=texts[idx], speaker=speaker, language=language)
            results[idx] = wav
            print(f"Thread {idx} finished.")
        except Exception as e:
            print(f"Thread {idx} failed: {e}")
            exceptions[idx] = traceback.format_exc()
            
    threads = []
    for i in range(num_threads):
        t = threading.Thread(target=worker, args=(i,))
        threads.append(t)
        t.start()
        
    for t in threads:
        t.join()
        
    # Check for exceptions
    for i, exc in enumerate(exceptions):
        assert exc is None, f"Thread {i} threw an exception: {exc}"
        
    # Check that we actually got waveforms
    for i, wav in enumerate(results):
        assert wav is not None, f"Thread {i} returned None."
        assert len(wav) > 0, f"Thread {i} returned an empty waveform."
        
    print("All threads successfully completed without race condition exceptions!")

if __name__ == "__main__":
    pytest.main(["-v", __file__])
