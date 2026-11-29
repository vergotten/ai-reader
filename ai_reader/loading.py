"""One lock for loading the big models.

The TTS engines and RUAccent are loaded from different threads (reading, export, the book-wide stress pass),
and they import the same libraries. transformers builds its namespace lazily, and two threads importing it at
once can see it half-built: "cannot import name 'pipeline' from 'transformers'". Loads therefore take turns.

Lock order: MODEL_LOADING first, then a component's own lock (the F5-TTS loader loads RUAccent inside its own
load, which is why this is re-entrant).
"""

import threading

MODEL_LOADING = threading.RLock()
