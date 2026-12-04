from mathsolver.core.config import Settings


def test_yaml_values_loaded():
    s = Settings()
    assert s.vlm.base_url == "http://localhost:8001/v1"
    assert s.vlm.request_model == "Qwen2.5-VL-3B-Instruct"
    assert s.preprocess.max_side == 1024


def test_env_overrides_yaml(monkeypatch):
    monkeypatch.setenv("MATHSOLVER_VLM__BASE_URL", "http://gpu-box:9000/v1")
    monkeypatch.setenv("MATHSOLVER_VLM__ADAPTER", "sft-v1")
    s = Settings()
    assert s.vlm.base_url == "http://gpu-box:9000/v1"
    assert s.vlm.request_model == "sft-v1"  # adapter takes precedence as the model id
    assert s.vlm.model == "Qwen2.5-VL-3B-Instruct"  # untouched keys still come from YAML


def test_missing_yaml_falls_back_to_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("MATHSOLVER_CONFIG", str(tmp_path / "nope.yaml"))
    assert Settings().api.port == 8080
