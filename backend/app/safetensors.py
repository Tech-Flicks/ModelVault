"""Turn safetensors files into downloadable models, and read their headers.

There are two kinds, and both are described like the quants in `quants.py`:

* folder: weights plus the configuration and tokenizer next to them, for vLLM and Transformers. A
  Diffusers pipeline is one too, spread over several subfolders.
* file: weights that stand alone, the way ComfyUI loads them.

Both depend only on names, so a repository's file list and a folder on the volume are read alike.
"""

import json
import math
import re
import struct
from collections import defaultdict
from pathlib import Path

EXT = ".safetensors"
# What a model folder needs besides its weights. Pictures, pickled weights and other formats stay out.
SUPPORT = re.compile(r"\.(json|txt|model|py|jinja|tiktoken|ya?ml|spm|bpe)$|^(licen[sc]e|notice)[^/]*$", re.I)
NOT_SUPPORT = re.compile(r"\.(bin|msgpack|onnx|h5)\.index\b|^(requirements.*\.txt|trainer_state\.json|training_args.*)$", re.I)
SHARD = re.compile(r"^(.+?)(?:\.safetensors)?[-_.](\d+)-of-(\d+)(?:\.([a-z]\w*))?$", re.I)
USUAL = re.compile(r"^((?:diffusion_)?(?:pytorch_)?model)(?:\.([a-z]\w*))?$", re.I)
INDEX = re.compile(r"^(.+)\.safetensors\.index(?:\.([a-z]\w*))?\.json$", re.I)
# The same weights again, for other programs.
COPIES = {"original", "onnx", "openvino", "metal", "coreml", "flax"}
# The modules of a Sentence Transformers model: `1_Pooling`, `2_Dense`.
MODULE = re.compile(r"^\d+_\w+$")
CONFIGS = ("config.json", "params.json", "adapter_config.json", "model_index.json")  # written last, see _support

QUANT = re.compile(
    r"(?<![a-z0-9])(fp8(?:_e\d\w+)?(?:_(?:mixed_)?scaled)?|fp4|fp16|fp32|bf16|nvfp4|nf4|int[48]|w\d+a\d+|awq|gptq|bnb-4bit|[48]-?bits?)(?![a-z0-9])", re.I
)

# ComfyUI's folder names, and what people call the same folders in their repositories.
PARTS = {
    "checkpoints": "checkpoints", "checkpoint": "checkpoints",
    "diffusion_models": "diffusion_models", "diffusion_model": "diffusion_models", "unet": "diffusion_models",
    "text_encoders": "text_encoders", "text_encoder": "text_encoders", "clip": "text_encoders",
    "clip_vision": "clip_vision", "audio_encoders": "audio_encoders",
    "vae": "vae", "vaes": "vae", "loras": "loras", "lora": "loras", "embeddings": "embeddings",
    "controlnet": "controlnet", "controlnets": "controlnet", "model_patches": "model_patches",
    "upscale_models": "upscale_models", "latent_upscale_models": "latent_upscale_models", "style_models": "style_models",
}
PART_NAMES = [
    ("loras", re.compile(r"(?<![a-z])loras?(?![a-z])", re.I)),
    ("vae", re.compile(r"(?<![a-z0-9])(vae|ae)(?![a-z])", re.I)),
    ("controlnet", re.compile(r"controlnet", re.I)),
    ("clip_vision", re.compile(r"clip[-_]vision", re.I)),
    ("text_encoders", re.compile(r"text[-_]encoder|(?<![a-z])(u?mt5|t5xxl|clip[-_][lgh])(?![a-z])", re.I)),
]


class SafetensorsError(ValueError):
    pass


def is_support(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return bool(SUPPORT.search(name)) and not NOT_SUPPORT.search(name)


def quant_label(name: str) -> str | None:
    found = QUANT.findall(name)
    return found[-1].upper() if found else None


def folder_part(folder: str) -> str | None:
    return next((PARTS[d.lower()] for d in reversed(folder.split("/")) if d.lower() in PARTS), None)


def part(path: str) -> str | None:
    """Which of ComfyUI's model folders a file belongs in, as far as its name tells."""
    folder, name = _split(path)
    return folder_part(folder) or next((p for p, pattern in PART_NAMES if pattern.search(name)), None)


def _split(path: str) -> tuple[str, str]:
    folder, _, name = path.rpartition("/")
    return folder, name


def _join(folder: str, name: str) -> str:
    return f"{folder}/{name}" if folder else name


def _within(folder: str, root: str) -> bool:
    return not root or folder == root or folder.startswith(root + "/")


class _Set:
    """One file, or all the shards of a split one."""

    def __init__(self, folder: str, base: str, count: int, late: str | None):
        usual = USUAL.match(base)
        self.folder, self.total, self.files, self.numbers = folder, count, [], set()
        self.usual = bool(usual)
        self.precision = ((usual and usual[2]) or late or "").lower() or None
        # Like a quant's key: the path with the shard numbers left out.
        self.key = _join(folder, f"{base}{f'.{late}' if late else ''}{EXT}")
        self.base = base

    @property
    def size(self) -> int:
        return sum(f["size"] or 0 for f in self.files)

    @property
    def complete(self) -> bool:
        # Most count from 1. Some count from 0, and of those some up to the total, one more than it says.
        return any(self.numbers >= set(range(first, first + self.total)) for first in (0, 1))

    @property
    def count(self) -> int:
        return max(self.total, len(self.files))


def group(files: list[dict], read_index, name: str = "") -> list[dict]:
    """Variants made of safetensors, whole folders first.

    `read_index(path)` returns the file names listed in a `.safetensors.index.json`, or None when it
    cannot be read. It is only called when the names alone leave open which files are one model.
    `name` is what to call a model that sits at the top.
    """
    weights: dict[str, dict[str, _Set]] = defaultdict(dict)
    others: dict[str, list[dict]] = defaultdict(list)
    for f in files:
        folder, fname = _split(f["path"])
        if fname.lower().endswith(EXT):
            stem = fname[: -len(EXT)]
            m = SHARD.match(stem)
            base, count, late = (m[1], int(m[3]), m[4]) if m else (stem, 1, None)
            s = _Set(folder, base, count, late)
            known = weights[folder].get(f"{s.key}:{count}")
            if not known:
                known = weights[folder][f"{s.key}:{count}"] = s
            known.files.append(f)
            known.numbers.add(int(m[2]) if m else 1)
        elif is_support(fname):
            others[folder].append(f)
    if not weights:
        return []
    for sets in weights.values():
        for s in sets.values():
            s.files.sort(key=lambda f: f["path"])

    names = {d: {_split(f["path"])[1] for f in fs} for d, fs in others.items()}
    out, used = [], set()

    def folder_variant(root: str, parts: list[_Set], complete: bool, precision=None, kind="model") -> None:
        own = {s.folder for s in parts}
        support = _support(root, own, weights, others, precision, kind)
        main = parts[0]
        used.update(id(s) for s in parts)
        title = root.rsplit("/", 1)[-1] or name
        quant = precision.upper() if precision else quant_label(title)
        label = quant or {"pipeline": "Diffusers", "adapter": "LoRA"}.get(kind, "Safetensors")
        if kind == "mistral":
            label = "Mistral format"
        weight_files = [f for s in parts for f in s.files]
        out.append({
            "key": main.key, "format": "folder", "kind": kind, "root": root, "name": title, "quant": quant, "label": label,
            "bits": None, "part": None, "files": [*weight_files, *support],
            "size": sum(f["size"] or 0 for f in (*weight_files, *support)),
            "shards": sum(s.count for s in parts), "weights": len(weight_files), "complete": complete,
        })

    # Diffusers pipelines: the components sit in subfolders, each with its own configuration.
    for root in sorted(d for d, n in names.items() if "model_index.json" in n):
        components = {}
        for d, sets in weights.items():
            if _split(d)[0] == root and d != root and "config.json" in names.get(d, ()):
                if main := _by_precision(sets.values()):
                    components[d] = main
        if not components:
            continue
        biggest = max(components, key=lambda d: max(s.size for s in components[d].values()))
        for precision in components[biggest]:
            parts = [components[biggest][precision]]
            for d, main in sorted(components.items()):
                if d != biggest:
                    # Small components are often published in one precision only.
                    parts.append(main.get(precision) or main.get(None) or next(iter(main.values())))
            folder_variant(root, parts, all(s.complete for s in parts), precision, "pipeline")
        for main in components.values():
            used.update(id(s) for s in main.values())

    for d, sets in sorted(weights.items()):
        have, free = names.get(d, set()), [s for s in sets.values() if id(s) not in used]
        if "config.json" not in have and "params.json" not in have and "adapter_config.json" not in have:
            continue
        if MODULE.match(d.rsplit("/", 1)[-1]) and "modules.json" in names.get(_split(d)[0], ()):
            continue  # part of the model one level up
        mistral = [s for s in free if s.base.lower().startswith("consolidated")]
        adapter = [s for s in free if s.base.lower() == "adapter_model"] if "adapter_config.json" in have else []
        rest = [s for s in free if s not in mistral and s not in adapter]
        main = _by_precision(rest) if "config.json" in have else {}
        if "config.json" in have and rest:
            odd = [s for s in rest if s not in main.values()]
            listed, complete = None, True
            index = next((n for n in sorted(have) if (m := INDEX.match(n)) and not m[2] and not m[1].lower().startswith("consolidated")), None)
            if index and (odd or any(0 in s.numbers for s in main.values())):
                listed = read_index(_join(d, index))
                # Without the list, a file too many is better than a model that does not load.
                more = [s for s in odd if listed is None or any(_split(f["path"])[1] in listed for f in s.files)]
                if listed is not None:
                    complete = listed <= {_split(f["path"])[1] for s in rest for f in s.files}
            elif not main:
                more = [s for s in odd if s.count > 1]
            else:
                more = []
            if None in main or not main:
                parts = ([main[None]] if main else []) + sorted(more, key=lambda s: (-s.size, s.key))
                if parts:
                    main = {**main, None: parts[0]}
                    modules = [s for sub, subsets in weights.items() if "modules.json" in have and _split(sub)[0] == d and sub != d
                               and MODULE.match(sub.rsplit("/", 1)[-1]) for s in subsets.values()]
                    parts += modules
                    folder_variant(d, parts, complete and all(s.complete for s in parts))
            for precision, s in main.items():
                if precision:
                    folder_variant(d, [s], s.complete, precision)
        for s in mistral:
            if "params.json" in have or not main:
                folder_variant(d, [s], s.complete, kind="mistral" if "params.json" in have else "model")
        for s in adapter:
            folder_variant(d, [s], s.complete, kind="adapter")

    singles = []
    for sets in weights.values():
        for s in sets.values():
            if id(s) in used:
                continue
            title = _split(s.key)[1][: -len(EXT)]
            singles.append({
                "key": s.key, "format": "file", "kind": "file", "root": s.folder, "name": title, "quant": quant_label(title), "label": title,
                "bits": None, "part": part(s.key), "files": s.files, "size": s.size, "shards": s.count, "weights": len(s.files),
                "complete": s.complete,
            })
    out.sort(key=lambda v: (v["root"].count("/") if v["root"] else -1, v["size"]))
    singles.sort(key=lambda v: (v["part"] or "", v["key"]))
    return out + singles


def _by_precision(sets) -> dict[str | None, _Set]:
    """The sets with the usual names, one per precision: `model`, `model.fp16`."""
    out: dict[str | None, _Set] = {}
    for s in sets:
        if s.usual and (s.precision not in out or s.count > out[s.precision].count):
            out[s.precision] = s
    return dict(sorted(out.items(), key=lambda i: i[0] or ""))


def _support(root: str, own: set[str], weights: dict, others: dict, precision: str | None, kind: str) -> list[dict]:
    """The small files that belong to a model, without those of other models further down."""
    found = []
    for d, files in others.items():
        if not _within(d, root):
            continue
        up = d
        while up != root and up not in weights:
            up = _split(up)[0]
        if up != root and up not in own:
            continue
        for f in files:
            if m := INDEX.match(_split(f["path"])[1]):
                if m[1].lower().startswith("consolidated") != (kind == "mistral"):
                    continue
                if (m[2] or "").lower() != (precision or "") and m[2]:
                    continue
            found.append(f)
    # A folder counts as a model once its configuration is there, so that arrives last. A download that
    # was cancelled halfway is then not mistaken for a finished one.
    return sorted(found, key=lambda f: (_split(f["path"])[1] in CONFIGS, f["path"].count("/") * -1, f["path"]))


# Reading files -----------------------------------------------------------------------------------

MAX_HEADER = 100_000_000  # the format's own limit
PACKED = {"I8", "U8", "I16", "U16", "I32", "U32", "I64", "U64", "BOOL"}


def _content(keys: list[str]) -> str | None:
    """Which of ComfyUI's model folders the tensors belong in."""
    def some(*words):
        return any(w in k for k in keys for w in words)

    if some("lora_", ".lora", "lokr_", "hada_"):
        return "loras"
    if some("first_stage_model.", "vae.decoder."):
        return "checkpoints"
    if some("model.diffusion_model.", "double_blocks.", "joint_blocks.", "transformer_blocks.", "input_blocks.") or any(k.startswith("blocks.") for k in keys):
        return "diffusion_models"
    if some("text_model.encoder", "encoder.block.0.layer", "model.layers.0.", "transformer.resblocks."):
        return "text_encoders"
    if some("decoder.up", "decoder.conv_in", "decoder.mid", "decoder.middle"):
        return "vae"
    return None


def read(path: Path) -> dict:
    """Parameters and types, from the header alone. Also notices a file that was cut off."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        start = f.read(8)
        if len(start) != 8:
            raise SafetensorsError("the file is too short")
        (n,) = struct.unpack("<Q", start)
        if n > MAX_HEADER or n + 8 > size:
            raise SafetensorsError("not a safetensors file, or it was cut off")
        try:
            header = json.loads(f.read(n))
            tensors = {k: v for k, v in header.items() if k != "__metadata__"}
            types: dict[str, int] = defaultdict(int)
            end = 0
            for t in tensors.values():
                types[t["dtype"]] += math.prod(t["shape"])
                end = max(end, t["data_offsets"][1])
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            raise SafetensorsError("its header cannot be read")
    if end + 8 + n != size:
        raise SafetensorsError("the file is not complete")
    return {"types": dict(types), "content": _content(list(tensors))}


def summary(types: dict[str, int]) -> dict:
    """{dtype, params} of a model, from the number of values of each type."""
    if not types:
        return {}
    main = max(types, key=types.get)
    # Packed 4-bit weights hold several parameters in one value, so counting them would mislead.
    packed = any(t in PACKED and n > 0.05 * sum(types.values()) for t, n in types.items())
    return {"dtype": None if main in PACKED else {"F8_E4M3": "FP8", "F8_E5M2": "FP8", "F16": "FP16", "F32": "FP32"}.get(main, main),
            "params": None if packed else sum(types.values())}


def read_index(path: Path) -> list[str]:
    return sorted(set(json.loads(path.read_text())["weight_map"].values()))


def read_config(path: Path) -> dict:
    """What a model folder says about itself."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("not a configuration")
    text = data.get("text_config") if isinstance(data.get("text_config"), dict) else {}
    context = data.get("max_position_embeddings") or text.get("max_position_embeddings")
    return {
        "architecture": data.get("model_type") or data.get("_class_name"),
        "context_length": context if isinstance(context, int) else None,
    }
