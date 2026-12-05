# Packaged routing profile

Routing counts per expert and layer (`{"counts": {"<layer>": [512 ints]}}`), recorded from ERNIE-5.5-Flash-Preview on a
mixed prompt set (the number of times the router selected each expert, recorded with `PASCAL_GGUF_TRACE_IDS`). Under swap residency the most used experts start on the device
instead of the lowest ids; heat admission then adapts to the live traffic. It changes only which experts start where, never
a result. Replace it with `PASCAL_GGUF_SWAP_PROFILE=/path/counts.json` (same format).
