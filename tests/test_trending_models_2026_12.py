"""Qwen-Image 2.1, Krea 2, FLUX.3 Klein, Qwen Image Edit Plus, Kandinsky 6.0 and
Speech To Text call their models the way the installed libraries expect.

Diffusers nodes run with ``run_pipeline_in_thread`` replaced, and the keyword
arguments they would pass are bound against the real ``__call__`` signature,
so a wrong argument fails here instead of after a multi-gigabyte download.
FLUX.3 is a Modular Diffusers pipeline whose ``__call__`` takes ``**kwargs``,
so its arguments are checked against the inputs its real blocks declare.
"""

import importlib
import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from nodetool.metadata.types import ImageRef, VideoRef
from nodetool.nodes.huggingface import image_to_image, text_to_image, text_to_video
from nodetool.nodes.huggingface.automatic_speech_recognition import (
    SpeechToText,
    speech_to_text_backend,
)
from nodetool.nodes.huggingface.image_to_image import QwenImageEditPlus
from nodetool.nodes.huggingface.text_to_image import (
    FLUX_3_KLEIN_PUP_REPO_ID,
    Flux3Klein,
    Krea2,
    QwenImage21,
    load_flux3_pipeline,
)
from nodetool.nodes.huggingface.text_to_video import Kandinsky6Video

pytest.importorskip("diffusers")

PIPELINES = {
    QwenImage21: "diffusers.pipelines.qwenimage21.pipeline_qwenimage21:QwenImage21Pipeline",
    Krea2: "diffusers.pipelines.krea2.pipeline_krea2:Krea2Pipeline",
    QwenImageEditPlus: "diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus:QwenImageEditPlusPipeline",
    Kandinsky6Video: "diffusers.pipelines.kandinsky6.pipeline_kandinsky6_ti2va:Kandinsky6TI2VAPipeline",
}
MODULES = {
    QwenImage21: text_to_image,
    Krea2: text_to_image,
    Flux3Klein: text_to_image,
    QwenImageEditPlus: image_to_image,
    Kandinsky6Video: text_to_video,
}


def _pipeline_class(node_cls):
    module, name = PIPELINES[node_cls].split(":")
    return getattr(importlib.import_module(module), name)


class _Context:
    def __init__(self):
        self.audio = None

    def post_message(self, _message):
        pass

    async def image_to_pil(self, _ref):
        return Image.new("RGBA", (1000, 750))

    async def image_from_pil(self, _image):
        return ImageRef(uri="out.png")

    async def audio_from_numpy(self, data, sample_rate, num_channels=1):
        self.audio = (data, sample_rate, num_channels)
        return SimpleNamespace(uri="out.wav")


async def _run(monkeypatch, node, pipeline=None):
    """Run ``node.process`` and return its result and the captured kwargs."""
    captured = {}

    async def run_pipeline(_self, **kwargs):
        captured.update(kwargs)
        if isinstance(node, Flux3Klein):
            return [Image.new("RGB", (8, 8))]
        return SimpleNamespace(
            images=[Image.new("RGB", (8, 8))],
            frames=[np.zeros((5, 8, 8, 3), dtype=np.float32)],
            audio=torch.zeros(1, 32),
        )

    async def frames_to_video(_context, frames, fps, **extra):
        captured["_fps"] = fps
        captured["_mux"] = extra
        return VideoRef(uri="out.mp4")

    module = MODULES[type(node)]
    monkeypatch.setattr(type(node), "run_pipeline_in_thread", run_pipeline)
    monkeypatch.setattr(module, "run_gc", lambda *_a, **_k: None)
    for name in ("video_from_frames", "video_from_frames_with_audio"):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, frames_to_video)

    node._pipeline = pipeline or SimpleNamespace(
        config=SimpleNamespace(sample_sigmas=None), audio_sample_rate=44_100
    )
    context = _Context()
    result = await node.process(context)
    return result, captured, context


def _bind(node_cls, captured):
    call_kwargs = {k: v for k, v in captured.items() if not k.startswith("_")}
    inspect.signature(_pipeline_class(node_cls).__call__).bind(None, **call_kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("node_cls", list(PIPELINES), ids=lambda c: c.__name__)
async def test_node_kwargs_match_the_real_pipeline_signature(monkeypatch, node_cls):
    node = node_cls(seed=3)
    if node_cls is QwenImageEditPlus:
        node.images = [ImageRef(uri="a.png")]
    _, captured, _ = await _run(monkeypatch, node)
    _bind(node_cls, captured)


@pytest.mark.parametrize(
    "node_cls",
    [QwenImage21, Krea2, Flux3Klein, QwenImageEditPlus, Kandinsky6Video, SpeechToText],
    ids=lambda c: c.__name__,
)
def test_default_model_is_recommended(node_cls):
    node = node_cls()
    repos = [m.repo_id for m in node_cls.get_recommended_models()]
    assert node.get_model_id() == repos[0]
    assert len(repos) == len(set(repos))
    for field in node_cls.get_basic_fields():
        assert field in node_cls.model_fields


@pytest.mark.asyncio
async def test_qwen_image_21_is_text_to_image_without_references(monkeypatch):
    _, kwargs, _ = await _run(monkeypatch, QwenImage21())
    _bind(QwenImage21, kwargs)
    assert kwargs["image"] is None
    # Width and height are left to the pipeline, which derives them from
    # output_resolution.
    assert "width" not in kwargs and "height" not in kwargs


@pytest.mark.asyncio
async def test_qwen_image_21_edits_with_references_and_snaps_size(monkeypatch):
    node = QwenImage21(
        images=[ImageRef(uri="a.png"), ImageRef(uri="b.png")], width=1000, height=770
    )
    _, kwargs, _ = await _run(monkeypatch, node)
    _bind(QwenImage21, kwargs)
    assert len(kwargs["image"]) == 2
    assert (kwargs["width"], kwargs["height"]) == (992, 768)


def test_qwen_image_21_progress_counts_the_checkpoint_schedule():
    node = QwenImage21(num_inference_steps=40)
    node._pipeline = SimpleNamespace(
        config=SimpleNamespace(sample_sigmas=[1.0, 0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05])
    )
    assert node._step_count() == 8
    node._pipeline = SimpleNamespace(config=SimpleNamespace(sample_sigmas=None))
    assert node._step_count() == 40


def test_qwen_image_21_pipeline_reads_sample_sigmas_from_its_config():
    """The premise of _step_count: the checkpoint's schedule lives in the config."""
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import (
        QwenImage21Pipeline,
    )

    assert "sample_sigmas" in inspect.signature(QwenImage21Pipeline.__init__).parameters


@pytest.mark.asyncio
async def test_krea_2_snaps_size_onto_its_16px_grid(monkeypatch):
    _, kwargs, _ = await _run(monkeypatch, Krea2(width=1000, height=770))
    assert (kwargs["width"], kwargs["height"]) == (992, 768)
    assert kwargs["guidance_scale"] == 0.0
    assert kwargs["negative_prompt"] is None


@pytest.mark.asyncio
async def test_qwen_image_edit_plus_takes_one_to_three_images(monkeypatch):
    node = QwenImageEditPlus(images=[ImageRef(uri="a.png")] * 3)
    _, kwargs, _ = await _run(monkeypatch, node)
    assert len(kwargs["image"]) == 3
    assert all(image.mode == "RGB" for image in kwargs["image"])
    assert kwargs["negative_prompt"] == " "

    with pytest.raises(ValueError, match="at most 3"):
        await _run(monkeypatch, QwenImageEditPlus(images=[ImageRef(uri="a.png")] * 4))
    with pytest.raises(ValueError, match="at least one"):
        await _run(monkeypatch, QwenImageEditPlus())


@pytest.mark.asyncio
async def test_kandinsky_6_muxes_its_mono_soundtrack(monkeypatch):
    node = Kandinsky6Video(image=ImageRef(uri="first.png"), fps=24)
    result, kwargs, context = await _run(monkeypatch, node)
    _bind(Kandinsky6Video, kwargs)
    assert kwargs["image"].mode == "RGB"
    assert kwargs["frame_rate"] == 24.0
    mux = kwargs["_mux"]
    assert mux["audio"].shape == (1, 32)
    assert mux["audio_sample_rate"] == 44_100
    assert context.audio[1:] == (44_100, 1)
    assert result["video"].uri == "out.mp4"


@pytest.mark.asyncio
async def test_kandinsky_6_without_audio_writes_a_silent_video(monkeypatch):
    node = Kandinsky6Video(sample_audio=False)
    captured = {}

    async def run_pipeline(_self, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(frames=[np.zeros((5, 8, 8, 3))], audio=None)

    async def frames_to_video(_context, frames, fps, **extra):
        captured["_mux"] = extra
        return VideoRef(uri="silent.mp4")

    monkeypatch.setattr(Kandinsky6Video, "run_pipeline_in_thread", run_pipeline)
    monkeypatch.setattr(text_to_video, "run_gc", lambda *_a, **_k: None)
    monkeypatch.setattr(text_to_video, "video_from_frames", frames_to_video)
    node._pipeline = SimpleNamespace()
    result = await node.process(_Context())
    assert captured["sample_audio"] is False
    assert captured["_mux"] == {}
    assert result["video"].uri == "silent.mp4"
    assert not result["audio"].is_set()


# ---------------------------------------------------------------------------
# FLUX.3 Klein (Modular Diffusers)
# ---------------------------------------------------------------------------


def _flux3_block_inputs(blocks_name: str) -> set[str]:
    import diffusers

    blocks = getattr(diffusers, blocks_name)()
    blocks.sub_blocks.pop("prompt_upsampler")
    return {param.name for param in blocks.inputs if param.name}


@pytest.mark.asyncio
@pytest.mark.parametrize("blocks_name", ["Flux3DistilledAutoBlocks", "Flux3AutoBlocks"])
async def test_flux3_kwargs_are_inputs_of_the_real_blocks(monkeypatch, blocks_name):
    node = Flux3Klein(
        images=[ImageRef(uri="a.png"), ImageRef(uri="b.png")],
        width=1000,
        height=770,
        seed=5,
    )
    node._pipeline = SimpleNamespace(guider=None)
    _, kwargs, _ = await _run(monkeypatch, node, pipeline=node._pipeline)

    assert kwargs.pop("output") == "images"
    assert set(kwargs) <= _flux3_block_inputs(blocks_name)
    assert (kwargs["width"], kwargs["height"]) == (992, 768)
    assert len(kwargs["image"]) == 2


def test_flux3_blocks_have_the_prompt_upsampler_step_the_loader_removes():
    import diffusers

    for name in ("Flux3DistilledAutoBlocks", "Flux3AutoBlocks"):
        assert "prompt_upsampler" in getattr(diffusers, name)().sub_blocks


class _Blocks:
    def __init__(self, names):
        self.sub_blocks = {name: object() for name in names}
        self.init_calls = []

    def init_pipeline(self, model_id, components_manager=None):
        self.init_calls.append((model_id, components_manager))
        return _FakeModularPipeline(self)


class _FakeModularPipeline:
    last = None

    def __init__(self, blocks):
        self._blocks = blocks
        self.loaded = None

    @property
    def blocks(self):
        return self._blocks

    @classmethod
    def from_pretrained(cls, model_id, components_manager=None):
        cls.last = cls(_Blocks(["prompt_upsampler", "text_encoder", "denoise"]))
        return cls.last

    def load_components(self, **kwargs):
        self.loaded = kwargs


class _FakeManager:
    def __init__(self):
        self.offload_device = None

    def enable_auto_cpu_offload(self, device):
        self.offload_device = device


def test_flux3_loader_drops_the_upsampler_by_default():
    pipeline = load_flux3_pipeline(
        _FakeModularPipeline, _FakeManager, "repo", torch.bfloat16, False, None
    )
    assert "prompt_upsampler" not in pipeline.blocks.sub_blocks
    assert pipeline is not _FakeModularPipeline.last
    assert pipeline.loaded == {"dtype": {"vae": torch.float32, "default": torch.bfloat16}}


def test_flux3_loader_keeps_the_upsampler_when_asked_and_offloads():
    pipeline = load_flux3_pipeline(
        _FakeModularPipeline, _FakeManager, "repo", torch.bfloat16, True, "cuda:0"
    )
    assert pipeline is _FakeModularPipeline.last
    assert "prompt_upsampler" in pipeline.blocks.sub_blocks


def test_flux3_guidance_overrides_for_one_run_and_restores_the_checkpoint_guider():
    from diffusers.guiders import ClassifierFreeGuidance

    original = ClassifierFreeGuidance(guidance_scale=3.5)
    updates = []

    class _Pipeline:
        guider = original

        def update_components(self, guider):
            updates.append(guider)
            self.guider = guider

    node = Flux3Klein(guidance_scale=2.0)
    node._pipeline = _Pipeline()
    node._apply_guidance()
    assert node._pipeline.guider.guidance_scale == 2.0

    node.guidance_scale = -1.0
    node._apply_guidance()
    assert node._pipeline.guider is original


@pytest.mark.asyncio
async def test_flux3_refuses_the_prompt_upsampler_as_the_image_model():
    node = Flux3Klein(model=Flux3Klein.get_recommended_models()[2])
    assert node.get_model_id() == FLUX_3_KLEIN_PUP_REPO_ID
    with pytest.raises(ValueError, match="prompt upsampler"):
        await node.preload_model(SimpleNamespace(device="cpu"))


@pytest.mark.asyncio
async def test_flux3_caps_reference_images(monkeypatch):
    node = Flux3Klein(images=[ImageRef(uri="a.png")] * 11)
    with pytest.raises(ValueError, match="at most 10"):
        await _run(monkeypatch, node, pipeline=SimpleNamespace(guider=None))


# ---------------------------------------------------------------------------
# Speech To Text
# ---------------------------------------------------------------------------


def test_speech_to_text_routes_each_model_type():
    assert speech_to_text_backend("parakeet_tdt") == "pipeline"
    assert speech_to_text_backend("parakeet_ctc") == "pipeline"
    assert speech_to_text_backend("qwen3_asr") == "qwen3_asr"
    assert speech_to_text_backend("cohere_asr") == "cohere_asr"


def test_asr_pipeline_decodes_parakeet_transducers():
    """The premise of the pipeline route: transformers' ASR pipeline knows TDT."""
    from transformers.pipelines import automatic_speech_recognition

    source = inspect.getsource(automatic_speech_recognition)
    assert '"parakeet_tdt"' in source


def test_speech_to_text_model_classes_exist():
    import transformers
    from transformers.models.auto import modeling_auto

    assert hasattr(transformers, "AutoModelForMultimodalLM")
    assert "qwen3_asr" in modeling_auto.MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES
    assert "cohere_asr" in modeling_auto.MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES
    qwen3_processor = importlib.import_module(
        "transformers.models.qwen3_asr.processing_qwen3_asr"
    )
    assert "apply_transcription_request" in dir(qwen3_processor.Qwen3ASRProcessor)


class _Inputs(dict):
    def to(self, *_a, **_k):
        return self


def test_speech_to_text_qwen3_asr_strips_the_prompt_and_parses():
    calls = {}

    class _Processor:
        def apply_transcription_request(self, audio, language, prompt):
            calls["request"] = (language, prompt)
            return _Inputs(input_ids=torch.zeros(1, 4, dtype=torch.long))

        def decode(self, generated, return_format):
            calls["decoded_width"] = generated.shape[1]
            calls["format"] = return_format
            return [" hello "]

    class _Model:
        device = "cpu"
        dtype = torch.float32

        def generate(self, max_new_tokens, **_inputs):
            return torch.zeros(1, 7, dtype=torch.long)

    node = SpeechToText(context="NodeTool")
    node._backend = "qwen3_asr"
    node._pipeline = _Model()
    node._processor = _Processor()
    assert node._transcribe_with_processor(np.zeros(16)) == " hello "
    assert calls["request"] == (None, "NodeTool")
    assert calls["decoded_width"] == 3
    assert calls["format"] == "transcription_only"


def test_speech_to_text_cohere_needs_a_language():
    node = SpeechToText()
    node._backend = "cohere_asr"
    node._pipeline = SimpleNamespace(device="cpu", dtype=torch.float32)
    node._processor = object()
    with pytest.raises(ValueError, match="language"):
        node._transcribe_with_processor(np.zeros(16))
