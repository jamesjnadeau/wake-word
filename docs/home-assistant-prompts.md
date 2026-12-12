# Prompts to hand to an agent with Home Assistant access

## A. openWakeWord add-on (HA voice pipeline wake word)
````
Task: install a custom openWakeWord model into my Home Assistant and wire it up.

Model (public repo jamesjnadeau/wake-word): models/computer_please_help_me.tflite
Raw URL: https://raw.githubusercontent.com/jamesjnadeau/wake-word/main/models/computer_please_help_me.tflite
HA's openWakeWord add-on loads custom models from /share/openwakeword/ (.tflite).

1. mkdir -p /share/openwakeword and download the .tflite there. Check it is ~256 KB (255,916 bytes), not an HTML error page.
2. Ensure the openWakeWord add-on is installed and running (Wyoming, port 10400). Restart it; confirm the log shows
   "computer_please_help_me" loaded.
3. Ensure the Wyoming integration points at it. In Settings -> Voice assistants pick the wake word "computer please help me".
4. Weak model (recall ~0.77, ~4.4 false positives/h at threshold 0.5). If the add-on exposes a threshold, try 0.7-0.8 and report
   the final value. Do not retrain or change the model; report problems back.
Constraints: no secrets in output; stop and ask for any password/approval.
Report: file path and size, log line showing the model loaded, final wake word and threshold.
````

## B. microWakeWord on Voice PE (ESPHome)
````
Task: install a custom on-device microWakeWord model on my Home Assistant Voice PE (ESP32-S3) via ESPHome.

JSON manifest: https://raw.githubusercontent.com/jamesjnadeau/wake-word/main/models/microwakeword/computer_please_help_me.json
Model (same folder, referenced by the manifest): .../computer_please_help_me.tflite (62,920 bytes).
Manifest: probability_cutoff 0.88, sliding_window_size 5, tensor_arena_size 28100. Reference: https://esphome.io/components/micro_wake_word/

1. Ensure the ESPHome Device Builder add-on is installed and the Voice PE is adopted; if not, tell me what adopting changes first.
2. Back up the device YAML. In the existing `micro_wake_word:` -> `models:` list add
   `- model: <manifest URL>` with `id: computer_please_help_me`, keeping the existing models. Inspect the config first
   (it may use packages/substitutions); do not guess the layout.
3. Validate, compile (report arena/RAM errors verbatim; do not alter the model), install OTA, confirm in the device log that the
   model loaded.
4. Settings -> Voice assistants: set the on-device wake word to "Computer please help me".
5. Test with me at ~1 m and ~3 m. Also test near-misses: "the computer needs help please" (95% false-fire in lab tests),
   "computer please help" (43%), "compute her please help me". Report what happens.
6. If it false-triggers, raise probability_cutoff (0.93, then 0.97); if it misses, lower it (0.81). Report the final value and
   trade-off. If neither works, stop and tell me (next step is retraining with more negatives).
Constraints: no secrets in output (Wi-Fi/API/OTA); ask before anything needing my password; on boot/connect failure restore the
backed-up YAML and reinstall.
Report: YAML diff, compile/install result, the log line showing the model loaded, final cutoff, per-phrase test results.
````
