"""How much memory a model needs for its context, worked out from the header of its GGUF file.

llama.cpp keeps keys and values for every token of the context, and how many depends on the model's
shape: layers that only look at a sliding window stop growing at the window, recurrent layers never
grow, and some models compress or share what they keep. This follows llama.cpp's own rules, for its
server's defaults: 16-bit cache, four requests at once out of one shared context.
"""

F16, F32 = 2, 4
SLOTS = 4
BATCH = 512  # tokens read at once, which a sliding window needs room for on top of itself
MAX_LAYERS = 512

# Models with a sliding window: every nth layer keeps the whole context. Used when the file does not
# say which layers do. True means the pattern starts with such a layer.
PATTERN = {
    "gemma2": (2, False), "gemma3": (6, False), "gemma3n": (5, False), "gpt-oss": (2, False), "llama4": (4, False),
    "cohere2": (4, False), "cohere2moe": (4, True), "exaone4": (4, False), "exaone-moe": (4, False), "olmo2": (4, False),
    "afmoe": (4, False), "plamo3": (8, False), "smallthinker": (4, True), "laguna": (4, True), "mellum": (4, False),
    "muse-glimmer": (4, False), "ricursive": (5, False), "limite": (4, False),
}
WINDOW = {"gemma2": 4096, "llama4": 8192, "exaone-moe": 128}  # when the file leaves it out
FIXED_WINDOW = {"llama4": 8192, "smallthinker": 4096}  # llama.cpp uses these whatever the file says
# Every nth layer is ordinary attention and the others are recurrent.
INTERVAL = {"qwen3next": 4, "qwen35": 4, "qwen35moe": 4, "qwen4exp": 4, "minimax-01": 8, "clover_moe": 4, "zonos3": 4}
RECURRENT = {"mamba", "mamba2", "rwkv6", "rwkv6qwen2", "rwkv7", "arwkv7"}  # no attention at all
# Sparse attention also keeps an index key for every token.
INDEXED = {"deepseek32", "glm-dsa", "hy_v4", "mistral-large4", "minimax-m3", "kimi-k31", "glm5-next", "qwen4exp", "dots3note"}


def _round(cells: int) -> int:
    return -(-cells // 256) * 256


def context_memory(meta: dict) -> dict | None:
    """What the context takes, in bytes: `per_token` for every token, `per_window_token` for the first
    `window` tokens, and `fixed`. None when the header does not say enough."""
    try:
        return _context_memory(meta)
    except (TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError):
        return None  # a header can say anything


def _context_memory(meta: dict) -> dict | None:
    arch = meta.get("general.architecture")

    def get(key: str, default=0):
        value = meta.get(f"{arch}.{key}")
        return default if value is None else value

    def per_layer(key: str, default) -> list:
        value = get(key, default)
        return value if isinstance(value, list) else [value] * total

    total = get("block_count")
    layers = total - get("nextn_predict_layers")
    if not 0 < layers <= total <= MAX_LAYERS or get("num_loops") > 1 or get("loop.count"):
        return None  # a model that runs its layers several times keeps more than its layers tell
    heads = per_layer("attention.head_count", 0)
    kv_heads = per_layer("attention.head_count_kv", heads)
    head = get("embedding_length") // heads[0] if heads[0] else 0
    key, value = get("attention.key_length", head), get("attention.value_length", head)
    key_swa, value_swa = get("attention.key_length_swa", key), get("attention.value_length_swa", value)
    if get("attention.key_length_mla"):
        value = value_swa = 0  # kept compressed, as keys alone

    window = get("attention.sliding_window", WINDOW.get(arch, 0))
    window = window and FIXED_WINDOW.get(arch, window)
    pattern = get("attention.sliding_window_pattern", None)
    if isinstance(pattern, list) and arch != "phi3":
        sliding = pattern
    elif arch == "lfm2":
        sliding = [True] * total
    elif arch in PATTERN and (arch != "exaone4" or layers == 64):
        nth, first = PATTERN[arch]
        nth = pattern or nth
        sliding = [i % nth != (0 if first else nth - 1) for i in range(total)]
    else:
        sliding = []
    if not window:
        sliding = []

    recurrent = per_layer("attention.recurrent_layers", None)
    if recurrent[0] is None:
        every = get("full_attention_interval", INTERVAL.get(arch, 0)) if arch in INTERVAL else 0
        recurrent = [arch in RECURRENT or bool(every) and (i + 1) % every != 0 for i in range(total)]
    own = range(layers)  # layers with a cache of their own. Others read an earlier layer's.
    if arch == "gemma3n":
        own = range(min(layers, 20))
    elif get("attention.shared_kv_layers"):
        own = range(min(layers, total - get("attention.shared_kv_layers")))
    source = get("attention.kv_source_map", None)
    if source:
        own = [i for i in own if source[i] == i]

    per_token = per_window_token = fixed = 0
    cells = _round(window * SLOTS + BATCH)
    if arch in ("deepseek4", "deepseek41"):
        # A window of full keys, older tokens in groups of 2 to 128, and separate ones for every slot.
        cells = _round(window + BATCH) * SLOTS
        per_window_token = layers * key * F16
        index = get("attention.indexer.key_length")
        sources = get("attention.kv_source_layers", range(layers))
        for i, ratio in enumerate(get("attention.compress_ratios", [])[:layers]):
            if ratio and i in sources:
                per_token += (key + (index if arch == "deepseek41" or ratio == 4 else 0)) * F16 * SLOTS / ratio
    else:
        feed_forward = per_layer("feed_forward_length", 0)
        for i in own:
            if recurrent[i] or (arch.startswith("nemotron_h") and feed_forward[i]):  # its layers do one thing each
                continue
            if i < len(sliding) and sliding[i]:
                per_window_token += kv_heads[i] * (key_swa + value_swa) * F16
            else:
                per_token += kv_heads[i] * (key + value) * F16
    if arch in INDEXED and get("attention.indexer.top_k"):
        types = per_layer("attention.indexer.types", 1)
        rows = 3 if get("attention.indexer.kpool") and arch == "glm5-next" else 2 if arch == "qwen4exp" else 1
        first = get("leading_dense_block_count") if arch == "minimax-m3" else 0
        indexed = sum(bool(types[i]) and not recurrent[i] and bool(kv_heads[i]) for i in range(first, layers))
        per_token += indexed * (get("attention.indexer.key_length") * rows + (value if arch == "minimax-m3" else 0)) * F16

    inner, state = get("ssm.inner_size"), get("ssm.state_size")
    count = sum(bool(recurrent[i]) or not kv_heads[i] or arch == "falcon-h1" for i in range(layers))
    if inner and count:
        conv = max(get("ssm.conv_kernel") - 1, 0) * (inner + 2 * get("ssm.group_count") * state)
        fixed = count * (conv + state * inner) * F32 * SLOTS
    if min(per_token, per_window_token, fixed) < 0 or not per_token + per_window_token + fixed:
        return None
    per_token += BATCH * F16  # the mask that says which tokens can see each other
    return {"per_token": round(per_token), "window": cells if per_window_token else 0,
            "per_window_token": round(per_window_token), "fixed": round(fixed)}
