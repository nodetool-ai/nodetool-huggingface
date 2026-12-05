from __future__ import annotations

import datetime
import logging
from typing import TYPE_CHECKING, TypedDict, Any
from nodetool.config.logging_config import get_logger
from nodetool.metadata.types import (
    AudioRef,
    AudioChunk,
    HFAutomaticSpeechRecognition,
    HuggingFaceModel,
)
from nodetool.nodes.huggingface.huggingface_pipeline import HuggingFacePipelineNode
from nodetool.workflows.base_node import BaseNode
from nodetool.workflows.processing_context import ProcessingContext
from nodetool.workflows.memory_utils import run_gc

from pydantic import Field
from enum import Enum

if TYPE_CHECKING:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    from transformers.pipelines.automatic_speech_recognition import (
        AutomaticSpeechRecognitionPipeline,
    )

logger = get_logger(__name__)


class WhisperLanguage(str, Enum):
    NONE = "auto_detect"
    SPANISH = "spanish"
    ITALIAN = "italian"
    KOREAN = "korean"
    PORTUGUESE = "portuguese"
    ENGLISH = "english"
    JAPANESE = "japanese"
    GERMAN = "german"
    RUSSIAN = "russian"
    DUTCH = "dutch"
    POLISH = "polish"
    CATALAN = "catalan"
    FRENCH = "french"
    INDONESIAN = "indonesian"
    UKRAINIAN = "ukrainian"
    TURKISH = "turkish"
    MALAY = "malay"
    SWEDISH = "swedish"
    MANDARIN = "mandarin"
    FINNISH = "finnish"
    NORWEGIAN = "norwegian"
    ROMANIAN = "romanian"
    THAI = "thai"
    VIETNAMESE = "vietnamese"
    SLOVAK = "slovak"
    ARABIC = "arabic"
    CZECH = "czech"
    CROATIAN = "croatian"
    GREEK = "greek"
    SERBIAN = "serbian"
    DANISH = "danish"
    BULGARIAN = "bulgarian"
    HUNGARIAN = "hungarian"
    FILIPINO = "filipino"
    BOSNIAN = "bosnian"
    GALICIAN = "galician"
    MACEDONIAN = "macedonian"
    HINDI = "hindi"
    ESTONIAN = "estonian"
    SLOVENIAN = "slovenian"
    TAMIL = "tamil"
    LATVIAN = "latvian"
    AZERBAIJANI = "azerbaijani"
    URDU = "urdu"
    LITHUANIAN = "lithuanian"
    HEBREW = "hebrew"
    WELSH = "welsh"
    PERSIAN = "persian"
    ICELANDIC = "icelandic"
    KAZAKH = "kazakh"
    AFRIKAANS = "afrikaans"
    KANNADA = "kannada"
    MARATHI = "marathi"
    SWAHILI = "swahili"
    TELUGU = "telugu"
    MAORI = "maori"
    NEPALI = "nepali"
    ARMENIAN = "armenian"
    BELARUSIAN = "belarusian"
    GUJARATI = "gujarati"
    PUNJABI = "punjabi"
    BENGALI = "bengali"


class Task(str, Enum):
    TRANSCRIBE = "transcribe"
    TRANSLATE = "translate"


class Timestamps(str, Enum):
    NONE = "none"
    WORD = "word"
    SENTENCE = "sentence"


class Whisper(HuggingFacePipelineNode):
    """
    Converts speech to text using OpenAI's Whisper models with multilingual support.
    asr, automatic-speech-recognition, speech-to-text, translate, transcribe, audio, huggingface

    Use cases:
    - Transcribe audio files into text for documentation or analysis
    - Enable voice input for chatbots and virtual assistants
    - Create subtitles and closed captions for videos
    - Translate speech from one language to English
    - Build voice-controlled applications

    **Note:** Language selection follows Whisper's FLEURS benchmark word error rate ranking.
    Multiple model variants are available, optimized for different speed/accuracy trade-offs.

    **Links:**
    - https://github.com/openai/whisper
    - https://platform.openai.com/docs/guides/speech-to-text/supported-languages
    """

    model: HFAutomaticSpeechRecognition = Field(
        default=HFAutomaticSpeechRecognition(),
        title="Model",
        description="The Whisper model variant to use. Larger models (large-v3) offer better accuracy; smaller models (small, tiny) are faster. Turbo and Distil-Whisper variants balance speed and quality.",
    )
    audio: AudioRef = Field(
        default=AudioRef(),
        title="Audio Input",
        description="The audio file to transcribe. Supports WAV, MP3, FLAC and other common formats.",
    )

    task: Task = Field(
        default=Task.TRANSCRIBE,
        title="Task",
        description="Choose 'transcribe' for speech-to-text in the original language, or 'translate' to convert any language to English.",
    )
    language: WhisperLanguage = Field(
        default=WhisperLanguage.NONE,
        title="Language",
        description="Specify the audio's language for better accuracy, or use 'auto_detect' to let the model identify it automatically.",
    )
    timestamps: Timestamps = Field(
        default=Timestamps.NONE,
        title="Timestamps",
        description="Choose 'word' for word-level timing, 'sentence' for phrase-level timing, or 'none' to disable timestamps.",
    )

    _pipeline: Any = None

    @classmethod
    def get_title(cls) -> str:
        return "Whisper"

    @classmethod
    def get_basic_fields(cls):
        return ["model", "audio", "task"]

    @classmethod
    def get_recommended_models(cls) -> list[HuggingFaceModel]:
        return [
            HFAutomaticSpeechRecognition(
                repo_id="openai/whisper-large-v3",
                allow_patterns=["model.safetensors", "*.json", "*.txt"],
            ),
            HFAutomaticSpeechRecognition(
                repo_id="openai/whisper-large-v3-turbo",
                allow_patterns=["model.safetensors", "*.json", "*.txt"],
            ),
            HFAutomaticSpeechRecognition(
                repo_id="openai/whisper-large-v2",
                allow_patterns=["model.safetensors", "*.json", "*.txt"],
            ),
            HFAutomaticSpeechRecognition(
                repo_id="openai/whisper-medium",
                allow_patterns=["model.safetensors", "*.json", "*.txt"],
            ),
            HFAutomaticSpeechRecognition(
                repo_id="openai/whisper-small",
                allow_patterns=["model.safetensors", "*.json", "*.txt"],
            ),
            # Distil-Whisper: ~6x faster than large-v3 at comparable WER
            HFAutomaticSpeechRecognition(
                repo_id="distil-whisper/distil-large-v3.5",
                allow_patterns=["model.safetensors", "*.json", "*.txt"],
            ),
            # Granite Speech + VibeVoice ASR
            HFAutomaticSpeechRecognition(
                repo_id="ibm-granite/granite-speech-4.1-2b",
            ),
            HFAutomaticSpeechRecognition(
                repo_id="microsoft/VibeVoice-ASR-HF",
            ),
        ]

    class OutputType(TypedDict):
        text: str
        chunks: list[AudioChunk]

    def required_inputs(self):
        return ["audio"]

    async def preload_model(self, context: ProcessingContext):
        logger.info("Initializing Whisper model...")
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        from nodetool.ml.core.model_manager import ModelManager

        pipeline_task = "automatic-speech-recognition"
        pipeline_cache_key = f"{self.model.repo_id}_{pipeline_task}"

        # Short-circuit on a cached pipeline: it already owns the model and the
        # processor, so rebuilding them would briefly duplicate the weights.
        cached_pipeline = ModelManager.get_model(pipeline_cache_key)
        if cached_pipeline is not None:
            self._pipeline = cached_pipeline
            logger.info("Reusing cached Whisper pipeline.")
            return

        torch_dtype = (
            torch.float16 if str(context.device).startswith("cuda") else torch.float32
        )

        # Debug: Track VRAM through initialization
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_before = torch.cuda.memory_allocated() / 1024 / 1024
            logger.info("[VRAM DEBUG] preload_model START: %.1fMB", mem_before)

        # The pipeline below is what gets cached, and it holds this model. A
        # second cache entry for the same weights makes the VRAM reclaim path
        # count them twice, so it stops offloading believing it freed double
        # what it actually did.
        model = await self.load_model(
            context=context,
            model_class=AutoModelForSpeechSeq2Seq,
            model_id=self.model.repo_id,
            variant=None,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            torch_dtype=torch_dtype,
            skip_cache=True,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_after_model = torch.cuda.memory_allocated() / 1024 / 1024
            logger.info(
                "[VRAM DEBUG] after load_model: %.1fMB (delta: %+.1fMB)",
                mem_after_model,
                mem_after_model - mem_before,
            )

        processor = AutoProcessor.from_pretrained(self.model.repo_id)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_after_proc = torch.cuda.memory_allocated() / 1024 / 1024
            logger.info(
                "[VRAM DEBUG] after AutoProcessor: %.1fMB (delta: %+.1fMB)",
                mem_after_proc,
                mem_after_proc - mem_after_model,
            )

        # Whisper handles both transcription and translation through the ASR
        # pipeline; translation is selected via generate_kwargs["task"].
        self._pipeline = await self.load_pipeline(
            context=context,
            pipeline_task=pipeline_task,
            model_id=model,
            cache_key=pipeline_cache_key,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=context.device,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_after_pipe = torch.cuda.memory_allocated() / 1024 / 1024
            logger.info(
                "[VRAM DEBUG] after load_pipeline: %.1fMB (delta: %+.1fMB)",
                mem_after_pipe,
                mem_after_pipe - mem_after_proc,
            )
            logger.info(
                "[VRAM DEBUG] preload_model TOTAL: %+.1fMB", mem_after_pipe - mem_before
            )

        logger.info("Whisper model initialized successfully.")

    async def move_to_device(self, device: str):
        assert self._pipeline
        self._pipeline.model.to(device)
        logger.info(f"Moved Whisper model to device: {device}")

    def _build_pipeline_kwargs(self) -> dict[str, Any]:
        """Map the node's Timestamps/language enums to what HF's ASR pipeline expects.

        HF's AutomaticSpeechRecognitionPipeline accepts:
            return_timestamps=True   -> segment-level ("sentence") timestamps
            return_timestamps="word" -> word-level timestamps
            return_timestamps=None   -> no timestamps
        Passing the literal "sentence" passes validation but yields no chunks.
        """
        if self.timestamps == Timestamps.WORD:
            return_timestamps: Any = "word"
        elif self.timestamps == Timestamps.SENTENCE:
            return_timestamps = True
        else:
            return_timestamps = None

        generate_kwargs: dict[str, Any] = {
            "language": (
                None if self.language.value == "auto_detect" else self.language.value
            ),
        }
        if self.task == Task.TRANSLATE:
            generate_kwargs["task"] = "translate"

        return {
            "return_timestamps": return_timestamps,
            "chunk_length_s": 30.0,
            "generate_kwargs": generate_kwargs,
        }

    async def process(self, context: ProcessingContext) -> OutputType:
        assert self._pipeline

        logger.info("Starting audio processing...")

        samples, _, _ = await context.audio_to_numpy(self.audio, sample_rate=16_000)

        pipeline_kwargs = self._build_pipeline_kwargs()

        result = await self.run_pipeline_in_thread(samples, **pipeline_kwargs)

        assert isinstance(result, dict)

        text = result.get("text", "")

        chunks = []
        if self.timestamps != Timestamps.NONE:
            raw_chunks = result.get("chunks", [])
            duration = len(samples) / 16_000

            for chunk in raw_chunks:
                try:
                    timestamp = chunk.get("timestamp")
                    # The pipeline reports (start, None) for a final chunk
                    # whose end it could not predict; it ends with the audio.
                    if (
                        timestamp
                        and len(timestamp) == 2
                        and isinstance(timestamp[0], (int, float))
                        and timestamp[1] is None
                    ):
                        timestamp = (timestamp[0], max(duration, timestamp[0]))
                    if (
                        timestamp
                        and len(timestamp) == 2
                        and all(isinstance(t, (int, float)) for t in timestamp)
                    ):
                        chunks.append(
                            AudioChunk(
                                timestamp=timestamp,
                                text=chunk.get("text", ""),
                            )
                        )
                except ValueError as e:
                    logger.warning(f"Skipping invalid chunk: {e}")

        logger.info("Audio processing completed successfully.")
        run_gc("After Whisper inference", log_before_after=False)
        return {
            "text": text,
            "chunks": chunks,
        }


# Model types the transformers ASR pipeline decodes end to end (transducers,
# CTC). Audio-LLM transcribers need their processor's own request format.
QWEN3_ASR_MODEL_TYPE = "qwen3_asr"
COHERE_ASR_MODEL_TYPE = "cohere_asr"
SPEECH_TO_TEXT_SAMPLE_RATE = 16_000
_SPEECH_TO_TEXT_ALLOW_PATTERNS = ["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"]


def speech_to_text_backend(model_type: str) -> str:
    """Which code path transcribes with a model of this ``config.model_type``."""
    if model_type == QWEN3_ASR_MODEL_TYPE:
        return "qwen3_asr"
    if model_type == COHERE_ASR_MODEL_TYPE:
        return "cohere_asr"
    return "pipeline"


class SpeechToText(HuggingFacePipelineNode):
    """
    Transcribes speech to text with recent open ASR models: NVIDIA Parakeet, Qwen3-ASR and Cohere Transcribe.
    asr, automatic-speech-recognition, speech-to-text, transcribe, parakeet, qwen3-asr, cohere, audio

    Use cases:
    - Transcribe long recordings quickly with Parakeet TDT 0.6B v3 (25 European languages)
    - Transcribe Chinese, its dialects and 30 languages with Qwen3-ASR
    - Bias the transcript toward names and jargon with a Qwen3-ASR context prompt
    - Transcribe 14 languages with Cohere Transcribe

    **Note:** Parakeet detects the language itself. Cohere Transcribe needs the
    language set. Qwen3-ASR detects it when language is empty. Cohere Transcribe
    is gated: accept its terms on Hugging Face and set HF_TOKEN.
    """

    model: HFAutomaticSpeechRecognition = Field(
        default=HFAutomaticSpeechRecognition(repo_id="nvidia/parakeet-tdt-0.6b-v3"),
        title="Model",
        description="The speech recognition model to use.",
    )
    audio: AudioRef = Field(
        default=AudioRef(),
        title="Audio Input",
        description="The audio to transcribe.",
    )
    language: str = Field(
        default="",
        description=(
            "Language of the audio as an ISO code such as 'en' or 'de'. Required by Cohere Transcribe, "
            "optional for Qwen3-ASR, ignored by Parakeet."
        ),
    )
    context: str = Field(
        default="",
        description="Qwen3-ASR only: names, terms or phrases to bias the transcription toward.",
    )
    max_new_tokens: int = Field(
        default=1024,
        description="Upper bound on generated tokens for Qwen3-ASR and Cohere Transcribe.",
        ge=16,
        le=8192,
    )

    _pipeline: Any = None
    _processor: Any = None
    _backend: str = "pipeline"

    @classmethod
    def get_title(cls) -> str:
        return "Speech To Text"

    @classmethod
    def get_basic_fields(cls):
        return ["model", "audio", "language"]

    @classmethod
    def get_recommended_models(cls) -> list[HuggingFaceModel]:
        return [
            HFAutomaticSpeechRecognition(
                repo_id="nvidia/parakeet-tdt-0.6b-v3",
                allow_patterns=_SPEECH_TO_TEXT_ALLOW_PATTERNS,
            ),
            HFAutomaticSpeechRecognition(
                repo_id="Qwen/Qwen3-ASR-1.7B-hf",
                allow_patterns=_SPEECH_TO_TEXT_ALLOW_PATTERNS,
            ),
            HFAutomaticSpeechRecognition(
                repo_id="CohereLabs/cohere-transcribe-03-2026",
                allow_patterns=_SPEECH_TO_TEXT_ALLOW_PATTERNS,
            ),
        ]

    def required_inputs(self):
        return ["audio"]

    def get_model_id(self) -> str:
        return self.model.repo_id or "nvidia/parakeet-tdt-0.6b-v3"

    async def preload_model(self, context: ProcessingContext):
        import torch
        from transformers import AutoConfig, AutoProcessor

        model_id = self.get_model_id()
        config = AutoConfig.from_pretrained(model_id)
        self._backend = speech_to_text_backend(config.model_type)
        torch_dtype = (
            torch.bfloat16 if str(context.device).startswith("cuda") else torch.float32
        )

        if self._backend == "pipeline":
            self._pipeline = await self.load_pipeline(
                context=context,
                pipeline_task="automatic-speech-recognition",
                model_id=model_id,
                torch_dtype=torch_dtype,
                device=context.device,
            )
            return

        if self._backend == "qwen3_asr":
            from transformers import AutoModelForMultimodalLM as model_class
        else:
            from transformers import AutoModelForSpeechSeq2Seq as model_class

        self._pipeline = await self.load_model(
            context=context,
            model_class=model_class,
            model_id=model_id,
            torch_dtype=torch_dtype,
        )
        self._processor = AutoProcessor.from_pretrained(model_id)

    async def move_to_device(self, device: str):
        if self._pipeline is None:
            return
        model = getattr(self._pipeline, "model", self._pipeline)
        model.to(device)

    def _transcribe_with_processor(self, samples: Any) -> str:
        import torch

        model = self._pipeline
        processor = self._processor
        if self._backend == "qwen3_asr":
            inputs = processor.apply_transcription_request(
                audio=samples,
                language=self.language or None,
                prompt=self.context or None,
            )
        else:
            if not self.language:
                raise ValueError(
                    "Cohere Transcribe needs the language of the audio, such as 'en'."
                )
            inputs = processor(
                samples,
                language=self.language,
                sampling_rate=SPEECH_TO_TEXT_SAMPLE_RATE,
                return_tensors="pt",
            )
        inputs = inputs.to(model.device, dtype=model.dtype)

        with torch.inference_mode():
            output_ids = model.generate(**inputs, max_new_tokens=self.max_new_tokens)

        if self._backend == "qwen3_asr":
            generated = output_ids[:, inputs["input_ids"].shape[1] :]
            return processor.decode(generated, return_format="transcription_only")[0]
        text = processor.decode(output_ids, skip_special_tokens=True)
        return text[0] if isinstance(text, list) else text

    async def process(self, context: ProcessingContext) -> str:
        import asyncio

        if self._pipeline is None:
            raise ValueError("Model not initialized")

        samples, _, _ = await context.audio_to_numpy(
            self.audio, sample_rate=SPEECH_TO_TEXT_SAMPLE_RATE
        )

        if self._backend == "pipeline":
            result = await self.run_pipeline_in_thread(samples)
            text = result.get("text", "") if isinstance(result, dict) else str(result)
        else:
            text = await asyncio.to_thread(self._transcribe_with_processor, samples)

        run_gc("After speech-to-text inference", log_before_after=False)
        return text.strip()

class ChunksToSRT(BaseNode):
    """
    Converts Whisper audio chunks to SubRip Subtitle (SRT) format for video captioning.
    subtitle, srt, whisper, transcription, captions

    Use cases:
    - Generate .srt subtitle files for video players
    - Create closed captions for accessibility compliance
    - Convert Whisper transcription output to industry-standard format
    - Build automated subtitle generation pipelines
    """

    chunks: list[AudioChunk] = Field(
        default=[],
        title="Audio Chunks",
        description="List of timestamped audio chunks from Whisper transcription output.",
    )

    time_offset: float = Field(
        default=0.0,
        title="Time Offset",
        description="Offset in seconds to add to all timestamps (useful when audio is from a clip within a longer video).",
    )

    def required_inputs(self):
        return ["chunks"]

    def _format_time(self, seconds: float) -> str:
        time = datetime.timedelta(seconds=seconds)
        return (datetime.datetime.min + time).strftime("%H:%M:%S,%f")[:-3]

    async def process(self, context: ProcessingContext) -> str:
        srt_lines = []
        for index, chunk in enumerate(self.chunks, start=1):
            start_time = chunk.timestamp[0] + self.time_offset
            end_time = chunk.timestamp[1] + self.time_offset

            srt_lines.extend(
                [
                    f"{index}",
                    f"{self._format_time(start_time)} --> {self._format_time(end_time)}",
                    f"{chunk.text.strip()}",
                    "",
                ]
            )

        return "\n".join(srt_lines)
