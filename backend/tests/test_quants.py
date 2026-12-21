import pytest

from app import quants
from app.hub import parse_reference, safe_path
from app.downloader import runs


@pytest.mark.parametrize(
    "path, label",
    [
        ("Qwen3.8-27B-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"),
        ("Qwen3.8-27B-UD-IQ1_S.gguf", "UD-IQ1_S"),
        ("BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", "BF16"),
        ("llama-2-7b.Q4_K_M.gguf", "Q4_K_M"),
        ("tinyllama-q4_0.gguf", "Q4_0"),
        ("Q8_0/model-00001-of-00003.gguf", "Q8_0"),
        ("model.gguf", None),
        ("Qwen2-7B.gguf", None),
        ("gemma-fp16.gguf", "FP16"),
        ("gemma-3-4b-it-Q4_0_4_8.gguf", "Q4_0_4_8"),
    ],
)
def test_label(path, label):
    assert quants.quant_label(path) == label


def files(*names):
    return [{"path": n, "size": 10, "sha256": None} for n in names]


def test_group_real_repository_layout():
    variants, companions = quants.group(files(
        "BF16/M-BF16-00001-of-00002.gguf", "BF16/M-BF16-00002-of-00002.gguf", "MTP/mtp-M-Q4_0.gguf", "M-Q4_0.gguf",
        "M-UD-Q4_K_XL.gguf", "imatrix_unsloth.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf", "README.md",
    ))
    assert {v["quant"]: len(v["files"]) for v in variants} == {"BF16": 2, "Q4_0": 1, "UD-Q4_K_XL": 1}
    assert [(c["kind"], c["quant"]) for c in companions] == [("draft", "Q4_0"), ("vision", "F16"), ("vision", "BF16")]
    assert quants.default_companions(companions) == ["mmproj-F16.gguf"]


def test_missing_shard_is_incomplete():
    variants, _ = quants.group(files("M-Q8_0-00001-of-00003.gguf", "M-Q8_0-00003-of-00003.gguf"))
    assert len(variants) == 1 and not variants[0]["complete"]


def test_imatrix_quants_are_models():
    assert quants.is_model_file("M-imatrix-Q4_K_M.gguf")
    assert not quants.is_model_file("M-imatrix.gguf")


@pytest.mark.parametrize(
    "text, want",
    [
        ("https://huggingface.co/a/b", ("a/b", "main", None, None)),
        ("huggingface.co/a/b/tree/main", ("a/b", "main", None, None)),
        ("https://huggingface.co/a/b/blob/main/x/y-Q4_0.gguf", ("a/b", "main", "x/y-Q4_0.gguf", None)),
        ("https://huggingface.co/a/b/resolve/v2/y.gguf?download=true", ("a/b", "v2", "y.gguf", None)),
        ("https://huggingface.co/a/b?show_file_info=y.gguf", ("a/b", "main", None, None)),
        ("ollama run hf.co/a/b:Q4_K_M", ("a/b", "main", None, "Q4_K_M")),
        ("hf.co/a/b:ud-q4_k_xl", ("a/b", "main", None, "UD-Q4_K_XL")),
        ("a/b", ("a/b", "main", None, None)),
        ("hf://a/b/y.gguf", ("a/b", "main", "y.gguf", None)),
        ("qwen 3 coder", None),
        ("qwen", None),
        ("https://example.com/a/b", None),
        ("https://huggingface.co/datasets/a/b", None),
        ("https://huggingface.co/a", None),
    ],
)
def test_parse_reference(text, want):
    got = parse_reference(text)
    assert (got and (got["repo"], got["revision"], got["path"], got["quant"])) == want


@pytest.mark.parametrize("path, ok", [("a/b.gguf", True), ("../b", False), ("/b", False), ("a//b", False), ("a\\b", False), ("", False)])
def test_safe_path(path, ok):
    assert safe_path(path) is ok


def test_runs():
    assert runs([0, 1, 2, 5, 6, 9]) == [(0, 2), (5, 6), (9, 9)]


def test_table_shared_by_every_quant_is_not_a_quant():
    variants, companions = quants.group(files(
        "M-IQ3_S-00001-of-00002.gguf", "M-Q4_K_S-00001-of-00002.gguf", "M-Q2_K-00001-of-00003.gguf",
        "ngram/M-ngram-BF16.gguf", "ngram/M-ngram-Q8_0.gguf", "mmproj-M-BF16.gguf",
    ))
    companions[1]["size"] = 20
    assert [v["quant"] for v in variants] == ["IQ3_S", "Q2_K", "Q4_K_S"]
    assert [c["kind"] for c in companions] == ["table", "table", "vision"]
    assert not any(v["complete"] for v in variants)  # on disk, a missing part is a missing part
    assert quants.pair_tables(variants, companions) == companions[1]["key"]
    parts = {v["quant"]: (v["complete"], v.get("table_part")) for v in variants}
    assert parts["IQ3_S"] == (True, "M-IQ3_S-00002-of-00002.gguf")
    assert parts["Q2_K"] == (False, None)  # two parts are missing, a table cannot be both


def test_only_a_table_completes_a_quant():
    variants, companions = quants.group(files("M-Q4_0-00001-of-00002.gguf", "Q8_0/M-Q8_0.gguf"))
    assert quants.pair_tables(variants, companions) is None
    assert {v["quant"]: v["complete"] for v in variants} == {"Q4_0": False, "Q8_0": True}


@pytest.mark.parametrize("path, kind", [("ngram/x.gguf", "table"), ("M-ngram-Q8_0.gguf", "table"), ("ngram-lm-7B-Q4_0.gguf", None)])
def test_table_names(path, kind):
    assert quants.companion_kind(path) == kind
