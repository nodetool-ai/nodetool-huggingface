from __future__ import annotations
from enum import Enum
import os
import asyncio
import logging
from typing import Any, TypedDict, TYPE_CHECKING, Optional

from pydantic import Field, field_validator

from nodetool.integrations.huggingface.huggingface_models import HF_FAST_CACHE
from nodetool.config.logging_config import get_logger
from nodetool.workflows.memory_utils import log_memory, run_gc
from nodetool.metadata.types import (
    HFFlux,
    HFQwenImage,
    HFStableDiffusionXL,
    HFTextToImage,
    HFControlNetFlux,
    HuggingFaceModel,
    ImageRef,
    TorchTensor,
)
from nodetool.nodes.huggingface.huggingface_pipeline import HuggingFacePipelineNode
from nodetool.huggingface.local_provider_utils import pipeline_progress_callback
from nodetool.huggingface.memory_utils import (
    apply_cpu_offload_if_needed,
    move_pipeline_to_device,
)
from nodetool.nodes.huggingface.stable_diffusion_base import (
    available_torch_dtype,
    is_mps_device,
    maybe_enable_cpu_offload,
    StableDiffusionBaseNode,
    StableDiffusionXLBase,
)
from nodetool.workflows.processing_context import ProcessingContext
from nodetool.workflows.types import NodeProgress, Notification, LogUpdate

import torch

if TYPE_CHECKING:
    import huggingface_hub
    from diffusers.pipelines.auto_pipeline import AutoPipelineForText2Image
    from diffusers.pipelines.chroma.pipeline_chroma import ChromaPipeline
    from diffusers.pipelines.flux.pipeline_flux import FluxPipeline
    from diffusers.pipelines.flux.pipeline_flux_control import FluxControlPipeline
    from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import (
        StableDiffusionPipeline,
    )
    from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import (
        StableDiffusionXLPipeline,
    )
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline
    from diffusers.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline

log = get_logger(__name__)


def _get_torch():
    """Lazy import for torch."""
    import torch

    return torch


def _enable_pytorch2_attention(pipeline: Any):
    """Enable PyTorch 2 scaled dot product attention to speed up inference."""
    enable_sdpa = getattr(pipeline, "enable_sdpa", None)

    if callable(enable_sdpa):
        try:
            enable_sdpa()
            pipeline_name = type(pipeline).__name__
            log.info(
                "Enabled PyTorch 2 scaled dot product attention for %s", pipeline_name
            )
        except Exception as e:
            log.warning("Failed to enable scaled dot product attention: %s", e)
    else:
        log.info("Scaled dot product attention not available on this pipeline")


def _apply_vae_optimizations(pipeline: Any):
    """Apply VAE slicing and channels_last layout when available."""
    if pipeline is None:
        return

    vae = getattr(pipeline, "vae", None)
    if vae is None:
        return

    if hasattr(vae, "enable_slicing"):
        try:
            vae.enable_slicing()
            log.debug("Enabled VAE slicing")
        except Exception as e:
            log.warning("Failed to enable VAE slicing: %s", e)

    try:
        vae.to(memory_format=torch.channels_last)
        log.debug("Set VAE to channels_last memory format")
    except Exception as e:
        log.warning("Failed to set VAE channels_last memory format: %s", e)


class StableDiffusion(StableDiffusionBaseNode):
    """
    Generates images from text prompts using Stable Diffusion 1.x/2.x models.
    image, generation, AI, text-to-image, SD, creative

    Use cases:
    - Create custom illustrations and artwork from text descriptions
    - Generate concept art for games, films, and creative projects
    - Produce unique visual content for marketing and media
    - Explore AI-generated art with extensive community models
    - Build image generation applications with well-understood architecture
    """

    width: int = Field(
        default=512,
        ge=256,
        le=1024,
        description="Output image width in pixels. 512 is standard for SD 1.x.",
    )
    height: int = Field(
        default=512,
        ge=256,
        le=1024,
        description="Output image height in pixels. 512 is standard for SD 1.x.",
    )
    _pipeline: Any = None

    @classmethod
    def get_basic_fields(cls):
        return super().get_basic_fields() + ["width", "height"]

    @classmethod
    def get_title(cls):
        return "Stable Diffusion"

    class OutputType(TypedDict):
        image: ImageRef | None
        latent: TorchTensor | None

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import (
            StableDiffusionPipeline,
        )

        await super().preload_model(context)
        self._pipeline = await self.load_model(
            context=context,
            model_class=StableDiffusionPipeline,
            model_id=self.model.repo_id,
            path=self.model.path,
            config="Lykon/DreamShaper",
            torch_dtype=self.get_torch_dtype(),
            variant=None,
        )
        assert self._pipeline is not None
        _enable_pytorch2_attention(self._pipeline)
        _apply_vae_optimizations(self._pipeline)
        self._set_scheduler(self.scheduler)
        await self._load_ip_adapter()

    async def process(self, context: ProcessingContext) -> OutputType:
        result = await self.run_pipeline(context, width=self.width, height=self.height)
        return {
            "image": result if isinstance(result, ImageRef) else None,
            "latent": result if isinstance(result, TorchTensor) else None,
        }


class StableDiffusionXL(StableDiffusionXLBase):
    """
    Generates high-resolution images from text prompts using Stable Diffusion XL.
    image, generation, AI, text-to-image, SDXL, high-resolution

    Use cases:
    - Create detailed, high-resolution images (1024x1024) from text
    - Generate marketing visuals and product imagery
    - Produce concept art and illustrations with enhanced detail
    - Create stock imagery and visual content for publications
    - Build professional image generation applications
    """

    _pipeline: Any = None

    @classmethod
    def get_title(cls):
        return "Stable Diffusion XL"

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import (
            StableDiffusionXLPipeline,
        )

        torch_dtype = self.get_torch_dtype()
        await self._load_sdxl_pipeline(
            context=context,
            pipeline_class=StableDiffusionXLPipeline,
            torch_dtype=torch_dtype,
            variant=None,
        )
        assert self._pipeline is not None
        _enable_pytorch2_attention(self._pipeline)
        _apply_vae_optimizations(self._pipeline)
        self._set_scheduler(self.scheduler)
        await self._load_ip_adapter()

    class OutputType(TypedDict):
        image: ImageRef | None
        latent: TorchTensor | None

    async def process(self, context) -> OutputType:
        result = await self.run_pipeline(context)
        return {
            "image": result if isinstance(result, ImageRef) else None,
            "latent": result if isinstance(result, TorchTensor) else None,
        }


class LoadTextToImageModel(HuggingFacePipelineNode):
    """
    Loads and validates a Hugging Face text-to-image model for use in downstream nodes.
    model-loader, text-to-image, pipeline

    Use cases:
    - Pre-load text-to-image models before running pipelines
    - Validate model availability and compatibility
    - Configure model settings for Text2Image processing
    """

    repo_id: str = Field(
        default="",
        description="The Hugging Face repository ID for the text-to-image model.",
    )

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.auto_pipeline import AutoPipelineForText2Image

        torch_dtype = available_torch_dtype()
        await self.load_model(
            context=context,
            model_id=self.repo_id,
            model_class=AutoPipelineForText2Image,
            torch_dtype=torch_dtype,
            use_safetensors=True,
            variant=None,
        )

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return [
            "repo_id",
        ]

    async def process(self, context: ProcessingContext) -> HFTextToImage:
        return HFTextToImage(
            repo_id=self.repo_id,
            variant=None,
        )


class Text2Image(HuggingFacePipelineNode):
    """
    Generates images from text prompts using AutoPipeline for automatic model detection.
    image, generation, AI, text-to-image, auto, flexible

    Use cases:
    - Generate images with automatic pipeline selection for any supported model
    - Quickly prototype with various text-to-image architectures
    - Build flexible workflows that adapt to different model types
    - Create images without needing pipeline-specific configuration
    """

    model: HFTextToImage = Field(
        default=HFTextToImage(),
        description="The text-to-image model. AutoPipeline automatically selects the correct pipeline type.",
    )

    prompt: str = Field(
        default="A cat holding a sign that says hello world",
        description="Text description of the image to generate. Be specific for better results.",
    )
    negative_prompt: str = Field(
        default="",
        description="Describe what to avoid in the image (e.g., 'blurry, low quality').",
    )
    num_inference_steps: int = Field(
        default=50,
        description="Denoising steps. 20-50 is typical; more steps = better quality but slower.",
        ge=1,
        le=100,
    )
    guidance_scale: float = Field(
        default=7.5,
        description="How strongly to follow the prompt. 7-9 is typical for SD models.",
        ge=1.0,
        le=20.0,
    )
    width: int = Field(
        default=512,
        description="Output image width in pixels.",
        ge=64,
        le=2048,
    )
    height: int = Field(
        default=512,
        description="Output image height in pixels.",
        ge=64,
        le=2048,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )

    _pipeline: Any = None

    @classmethod
    def get_title(cls) -> str:
        return "HF Text to Image"

    def get_model_id(self) -> str:
        return self.model.repo_id

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.auto_pipeline import AutoPipelineForText2Image

        torch_dtype = available_torch_dtype()
        self._pipeline = await self.load_model(
            context=context,
            model_id=self.get_model_id(),
            model_class=AutoPipelineForText2Image,
            torch_dtype=torch_dtype,
            variant=None,
        )
        _enable_pytorch2_attention(self._pipeline)
        _apply_vae_optimizations(self._pipeline)

    async def move_to_device(self, device: str):
        if self._pipeline is not None:
            try:
                move_pipeline_to_device(self._pipeline, device)
            except torch.OutOfMemoryError as e:
                raise ValueError(
                    "VRAM out of memory while moving TextToImage pipeline to device. "
                    "Enable 'CPU offload' in advanced node properties or reduce image size/steps."
                ) from e

    class OutputType(TypedDict):
        image: ImageRef | None
        latent: TorchTensor | None

    async def process(self, context: ProcessingContext) -> OutputType:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        # Set up the generator for reproducibility
        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        # Generate the image off the event loop
        def _run_pipeline_sync():
            call_kwargs = {
                "prompt": self.prompt,
                "negative_prompt": self.negative_prompt,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
                "width": self.width,
                "height": self.height,
                "generator": generator,
                "callback_on_step_end": pipeline_progress_callback(
                    self.id, self.num_inference_steps, context
                ),
            }
            with torch.inference_mode():
                return self._pipeline(**call_kwargs)

        output = await asyncio.to_thread(_run_pipeline_sync)

        image = output.images[0]
        result = await context.image_from_pil(image)

        return {
            "image": result,
            "latent": None,
        }

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return [
            "model",
            "prompt",
            "height",
            "width",
            "seed",
        ]


class FluxVariant(Enum):
    SCHNELL = "schnell"
    DEV = "dev"


class Flux(HuggingFacePipelineNode):
    """
    Generates high-quality images using Black Forest Labs' FLUX diffusion models.
    image, generation, AI, text-to-image, flux, high-quality

    Use cases:
    - Generate high-fidelity images with excellent text rendering
    - Fast generation with FLUX.1-schnell (4 steps)
    - High-quality generation with FLUX.1-dev
    - Build production image generation systems
    """

    variant: FluxVariant = Field(
        default=FluxVariant.DEV,
        description="FLUX variant: 'schnell' for fast 4-step generation, 'dev' for higher quality with more steps.",
    )
    enable_cpu_offload: bool = Field(
        default=False,
        description="Offload model components to CPU to reduce VRAM usage. "
        "Enable if you hit OOM.",
    )
    prompt: str = Field(
        default="A cat holding a sign that says hello world",
        description="Text description of the image to generate. FLUX excels at text rendering.",
    )
    guidance_scale: float = Field(
        default=3.5,
        description="Prompt adherence strength. Use 0.0 for schnell, 3-4 for dev.",
        ge=0.0,
        le=20.0,
    )
    width: int = Field(
        default=1024,
        description="Output image width in pixels. 1024 is recommended.",
        ge=64,
        le=2048,
    )
    height: int = Field(
        default=1024,
        description="Output image height in pixels. 1024 is recommended.",
        ge=64,
        le=2048,
    )
    num_inference_steps: int = Field(
        default=20,
        description="Denoising steps. Schnell uses 4 steps; dev uses 20-50.",
        ge=1,
        le=100,
    )
    max_sequence_length: int = Field(
        default=512,
        description="Maximum prompt length. Use 256 for schnell, 512 for dev.",
        ge=1,
        le=512,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )

    _pipeline: Any = None

    @classmethod
    def get_title(cls) -> str:
        return "Flux"

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return [
            "variant",
            "prompt",
            "height",
            "width",
            "seed",
        ]

    def _get_base_model(self, variant: FluxVariant) -> HFFlux:
        model_mapping = {
            FluxVariant.SCHNELL: HFFlux(
                repo_id="black-forest-labs/FLUX.1-schnell",
            ),
            FluxVariant.DEV: HFFlux(
                repo_id="black-forest-labs/FLUX.1-dev",
            ),
        }
        model = model_mapping.get(variant)
        if model is None:
            raise ValueError(f"Unknown variant: {variant}")
        return model

    @classmethod
    def get_recommended_models(cls) -> list[HFFlux]:
        return [
            HFFlux(repo_id="black-forest-labs/FLUX.1-schnell"),
            HFFlux(repo_id="black-forest-labs/FLUX.1-dev"),
        ]

    def get_model_id(self) -> str:
        return self._get_base_model(self.variant).repo_id

    async def preload_model(self, context: ProcessingContext):
        # Diffusers' lazy Flux import chain hangs on Windows when triggered
        # from a worker thread (asyncio.to_thread). The stdio worker warm-imports
        # it on the main thread at startup, so this is just a cache lookup.
        from diffusers.pipelines.flux.pipeline_flux import FluxPipeline

        torch_dtype = available_torch_dtype()

        log.info(f"Using torch_dtype: {torch_dtype}")

        repo_id = self.get_model_id()
        # Ensure model is present in cache
        if not await HF_FAST_CACHE.resolve(repo_id, "model_index.json"):
            raise ValueError(f"Model {repo_id} must be downloaded")

        hf_token = await context.get_secret("HF_TOKEN")
        log.info(f"Loading FLUX pipeline from {repo_id}...")
        self._pipeline = await self.load_model(
            context=context,
            model_id=repo_id,
            model_class=FluxPipeline,
            torch_dtype=torch_dtype,
            variant=None,
            device="cpu",
            token=hf_token,
        )

        _enable_pytorch2_attention(self._pipeline)
        _apply_vae_optimizations(self._pipeline)

        # Apply CPU offload if enabled and not already configured
        if self._pipeline is not None and self.enable_cpu_offload:
            from nodetool.huggingface.memory_utils import apply_cpu_offload_if_needed

            apply_cpu_offload_if_needed(self._pipeline, method="sequential")

    async def move_to_device(self, device: str):
        if self._pipeline is None:
            return

        pipeline_ref = self._pipeline

        # Pipeline.to() and CPU offload setup move multi-GB of weights — pure
        # CUDA/native work that blocks the asyncio event loop and starves the
        # stdio worker's stdin reader. Always run in a thread.
        def _do_move() -> None:
            if self.enable_cpu_offload:
                if device == "cpu":
                    pipeline_ref.to(device)
                elif device.startswith("cuda") or device == "mps":
                    from nodetool.huggingface.memory_utils import (
                        apply_cpu_offload_if_needed,
                    )

                    apply_cpu_offload_if_needed(
                        pipeline_ref, method="sequential", device=device
                    )
            else:
                pipeline_ref.to(device)
            _apply_vae_optimizations(pipeline_ref)

        try:
            await asyncio.to_thread(_do_move)
        except torch.OutOfMemoryError as e:
            raise ValueError(
                "VRAM out of memory while moving Flux to device. "
                "Try enabling 'CPU offload' in the advanced node properties, "
                "reduce image size, or lower steps."
            ) from e

    async def process(self, context: ProcessingContext) -> ImageRef:
        import threading

        import torch

        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        log_memory(
            f"Flux.process START (variant={self.variant.value}, {self.width}x{self.height})"
        )

        guidance_scale = self.guidance_scale
        num_inference_steps = self.num_inference_steps
        max_sequence_length = self.max_sequence_length

        if self.variant == FluxVariant.SCHNELL:
            guidance_scale = 0.0
            max_sequence_length = 256
            num_inference_steps = 4

        # Set up the generator for reproducibility
        generator = None
        if self.seed != -1:
            # The generator must live where the pipeline draws its latents, or
            # diffusers rejects it (a cuda generator for cpu latents).
            gen_device = (
                getattr(self._pipeline, "_execution_device", None) or context.device
            )
            generator = torch.Generator(device=gen_device).manual_seed(self.seed)

        # Cancellation event for signalling the inference thread to stop.
        # Checked in the progress callback and used to set pipeline._interrupt.
        cancel_event = threading.Event()

        pipeline_ref = self._pipeline
        import time as _time

        step_timer = {"last": _time.perf_counter(), "started": False}

        def progress_callback(
            pipeline: Any, step: int, timestep: int, callback_kwargs: dict
        ) -> dict:
            # Use diffusers' native _interrupt to skip remaining steps gracefully
            if cancel_event.is_set():
                log.info("Flux inference interrupted via cancel_event")
                pipeline._interrupt = True
                return callback_kwargs
            context.post_message(
                NodeProgress(
                    node_id=self.id,
                    progress=step,
                    total=num_inference_steps,
                )
            )
            now = _time.perf_counter()
            dt = now - step_timer["last"]
            step_timer["last"] = now
            tag = "warmup" if not step_timer["started"] else "step"
            step_timer["started"] = True
            log.info(f"Flux {tag} {step}/{num_inference_steps} took {dt:.2f}s")
            if step % 5 == 0:
                log_memory(f"Flux inference step {step}/{num_inference_steps}")
            # Free the denoising loop's fragmented segments right before VAE
            # decode. Without this the large decode buffer can't find a
            # contiguous block and spills over PCIe on Windows/WDDM (5s → 10min).
            if step == num_inference_steps - 1:
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            return callback_kwargs

        # Run GC before inference to free any unused memory
        run_gc("Before Flux inference", log_before_after=True)

        # VAE tiling for >1MP images only; small images do not need it.
        large_image = self.width * self.height > 1024 * 1024
        if large_image and hasattr(self._pipeline, "vae"):
            try:
                self._pipeline.vae.enable_tiling()
            except Exception as e:
                log.warning(f"Failed to enable VAE tiling: {e}")

        log.info(
            f"Starting Flux pipeline: {self.width}x{self.height}, {num_inference_steps} steps"
        )

        # Generate the image off the event loop
        def _run_pipeline_sync():
            with torch.inference_mode():
                t_pipe = _time.perf_counter()
                result = pipeline_ref(
                    prompt=self.prompt,
                    guidance_scale=guidance_scale,
                    height=self.height,
                    width=self.width,
                    num_inference_steps=num_inference_steps,
                    max_sequence_length=max_sequence_length,
                    generator=generator,
                    callback_on_step_end=progress_callback,
                    callback_on_step_end_tensor_inputs=["latents"],
                )
                t_vae = _time.perf_counter() - step_timer["last"]
                t_total = _time.perf_counter() - t_pipe
                log.info(
                    f"Flux VAE decoding completed in {t_vae:.2f}s "
                    f"(total pipeline: {t_total:.2f}s)"
                )
                return result

        # Use a per-step timeout: if no progress is made within this time,
        # the inference is considered stuck.
        # Allow generous time per step for slow GPUs.
        per_step_timeout = 120  # seconds per inference step
        total_timeout = (
            per_step_timeout * max(num_inference_steps, 4) + 60
        )  # extra buffer for VAE decode

        try:
            output = await asyncio.wait_for(
                asyncio.to_thread(_run_pipeline_sync),
                timeout=total_timeout,
            )
        except asyncio.TimeoutError:
            cancel_event.set()
            # Also set _interrupt directly on the pipeline for immediate effect
            pipeline_ref._interrupt = True
            run_gc("After Flux timeout")
            raise RuntimeError(
                f"Flux inference timed out after {total_timeout}s. "
                "The pipeline may be stuck. Try restarting the server, "
                "or reducing image size."
            )
        except torch.OutOfMemoryError as e:
            cancel_event.set()
            pipeline_ref._interrupt = True
            run_gc("After Flux OOM error")
            raise ValueError(
                "VRAM out of memory while running Flux. "
                "Try enabling 'CPU offload' in the advanced node properties "
                "(Enable CPU offload), reduce image size, or lower steps."
            ) from e
        except asyncio.CancelledError:
            # Signal the inference thread to abort at the next step via
            # both the cancel_event and the diffusers native _interrupt flag.
            cancel_event.set()
            pipeline_ref._interrupt = True
            raise

        log_memory("Flux inference completed")

        image = output.images[0]

        # Run GC after inference to clean up intermediate tensors
        run_gc("After Flux inference", log_before_after=True)

        return await context.image_from_pil(image)


class Chroma(HuggingFacePipelineNode):
    """
    Generates high-quality images from text prompts using Chroma, a Flux-based architecture with enhanced color control.
    image, generation, AI, text-to-image, flux, chroma, transformer, artistic

    Use cases:
    - Generate professional-quality images with precise color control
    - Create artistic images with advanced attention mechanisms
    - Produce images with optimized memory usage via CPU offload
    - Build creative applications requiring high-fidelity output
    """

    prompt: str = Field(
        default="A high-fashion close-up portrait of a blonde woman in clear sunglasses. The image uses a bold teal and red color split for dramatic lighting. The background is a simple teal-green. The photo is sharp and well-composed, and is designed for viewing with anaglyph 3D glasses for optimal effect. It looks professionally done.",
        description="Detailed text description of the image to generate.",
    )
    negative_prompt: str = Field(
        default="low quality, ugly, unfinished, out of focus, deformed, disfigure, blurry, smudged, restricted palette, flat colors",
        description="Describe what to avoid (e.g., 'blurry, low quality, distorted').",
    )
    guidance_scale: float = Field(
        default=3.0,
        description="Prompt adherence strength. 2-5 is typical for Chroma.",
        ge=0.0,
        le=30.0,
    )
    num_inference_steps: int = Field(
        default=40,
        description="Denoising steps. 30-50 is typical; more = better quality but slower.",
        ge=1,
        le=100,
    )
    height: int = Field(
        default=1024,
        description="Output image height in pixels.",
        ge=256,
        le=2048,
    )
    width: int = Field(
        default=1024,
        description="Output image width in pixels.",
        ge=256,
        le=2048,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    max_sequence_length: int = Field(
        default=512,
        description="Maximum prompt length in tokens.",
        ge=1,
        le=512,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Offload model components to CPU to reduce VRAM usage.",
    )
    enable_attention_slicing: bool = Field(
        default=True,
        description="Process attention in slices to reduce memory usage.",
    )

    _pipeline: Any = None

    @classmethod
    def get_recommended_models(cls) -> list[HFTextToImage]:
        return [
            HFTextToImage(
                repo_id="lodestones/Chroma",
                allow_patterns=[
                    "**/*.safetensors",
                    "**/*.json",
                    "**/*.txt",
                    "*.json",
                ],
            ),
        ]

    @classmethod
    def get_title(cls) -> str:
        return "Chroma"

    def get_model_id(self) -> str:
        return "lodestones/Chroma"

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.chroma.pipeline_chroma import ChromaPipeline

        torch_dtype = available_torch_dtype()
        # Load the pipeline with reduced precision when available
        self._pipeline = await self.load_model(
            context=context,
            model_id=self.get_model_id(),
            model_class=ChromaPipeline,
            torch_dtype=torch_dtype,
        )
        _enable_pytorch2_attention(self._pipeline)
        _apply_vae_optimizations(self._pipeline)

    async def move_to_device(self, device: str):
        if self._pipeline is not None:
            # Handle CPU offload case
            if self.enable_cpu_offload:
                # When moving to CPU, disable CPU offload and move all components to CPU
                if device == "cpu":
                    try:
                        move_pipeline_to_device(self._pipeline, device)
                    except torch.OutOfMemoryError as e:
                        raise ValueError(
                            "VRAM out of memory while moving Chroma pipeline to device. "
                            "Enable 'CPU offload' in the advanced node properties or reduce image size/steps."
                        ) from e
                # When moving to GPU with CPU offload, re-enable CPU offload
                elif device.startswith("cuda") or device == "mps":
                    apply_cpu_offload_if_needed(
                        self._pipeline, method="model", device=device
                    )
            else:
                # Normal device movement without CPU offload
                try:
                    move_pipeline_to_device(self._pipeline, device)
                except torch.OutOfMemoryError as e:
                    raise ValueError(
                        "VRAM out of memory while moving Chroma pipeline to device. "
                        "Try enabling 'CPU offload' in the advanced node properties, reduce image size, or lower steps."
                    ) from e

            if self.enable_attention_slicing and device != "cpu":
                self._pipeline.enable_attention_slicing()

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        # Set up the generator for reproducibility
        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        # Generate the image
        pipeline_kwargs = {
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "guidance_scale": self.guidance_scale,
            "num_inference_steps": self.num_inference_steps,
            "height": self.height,
            "width": self.width,
            "generator": generator,
            "max_sequence_length": self.max_sequence_length,
            "callback_on_step_end": pipeline_progress_callback(
                self.id, self.num_inference_steps, context
            ),
            "callback_on_step_end_tensor_inputs": ["latents"],
        }

        # Generate the image off the event loop
        pipeline = self._pipeline
        assert pipeline is not None

        def _run_pipeline_sync():
            with torch.inference_mode():
                return pipeline(**pipeline_kwargs)

        output = await asyncio.to_thread(_run_pipeline_sync)

        image = output.images[0]

        return await context.image_from_pil(image)

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return [
            "prompt",
            "height",
            "width",
            "seed",
        ]


# Example structured JSON prompt for FIBO. FIBO is trained exclusively on
# structured JSON captions and will not produce good results with freeform text.
# Use the FIBO-VLM-prompt-to-JSON or FIBO-gemini-prompt-to-JSON helper models to
# convert a freeform description into this structured format.
_FIBO_DEFAULT_PROMPT = """{
  "scene_description": "A close-up portrait of a golden retriever sitting in a sunlit meadow.",
  "subjects": [
    {
      "type": "animal",
      "description": "a happy golden retriever with a glossy coat, tongue out",
      "position": "center"
    }
  ],
  "lighting": {
    "type": "natural",
    "direction": "backlit",
    "time_of_day": "golden hour",
    "mood": "warm and soft"
  },
  "composition": {
    "framing": "close-up",
    "aspect_ratio": "1:1",
    "focal_point": "the dog's face"
  },
  "color": {
    "palette": "warm golden tones with soft green background",
    "saturation": "medium-high"
  },
  "camera": {
    "lens": "85mm",
    "aperture": "f/1.8",
    "depth_of_field": "shallow"
  },
  "style": "photorealistic, professional photography"
}"""


class Bria(HuggingFacePipelineNode):
    """
    Generates high-quality, commercial-ready images from text prompts using Bria 3.2.
    image, generation, AI, text-to-image, bria, transformer, commercial, licensed

    Use cases:
    - Generate commercial-ready images trained entirely on licensed data
    - Produce images with exceptional aesthetics and accurate text rendering
    - Create professional images using an efficient 4B-parameter MMDiT model
    - Build enterprise image generation applications with predictable licensing
    """

    prompt: str = Field(
        default="Photorealistic food photography of a stack of fluffy pancakes on a white plate, with maple syrup being poured over them. On top of the pancakes are the words 'BRIA 3.2' in bold, yellow, 3D letters. The background is dark and out of focus.",
        description="Detailed text description of the image to generate.",
    )
    negative_prompt: str = Field(
        default="",
        description="Describe what to avoid (e.g., 'blurry, low quality, distorted').",
    )
    guidance_scale: float = Field(
        default=5.0,
        description="Prompt adherence strength. Around 5 is typical for Bria 3.2.",
        ge=0.0,
        le=30.0,
    )
    num_inference_steps: int = Field(
        default=30,
        description="Denoising steps. 30-50 is typical; more = better quality but slower.",
        ge=1,
        le=100,
    )
    height: int = Field(
        default=1024,
        description="Output image height in pixels.",
        ge=256,
        le=2048,
    )
    width: int = Field(
        default=1024,
        description="Output image width in pixels.",
        ge=256,
        le=2048,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    max_sequence_length: int = Field(
        default=128,
        description="Maximum prompt length in tokens.",
        ge=1,
        le=512,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Offload model components to CPU to reduce VRAM usage.",
    )
    enable_attention_slicing: bool = Field(
        default=True,
        description="Process attention in slices to reduce memory usage.",
    )

    _pipeline: Any = None

    @classmethod
    def get_recommended_models(cls) -> list[HFTextToImage]:
        return [
            HFTextToImage(
                repo_id="briaai/BRIA-3.2",
                allow_patterns=[
                    "**/*.safetensors",
                    "**/*.json",
                    "**/*.txt",
                    "**/*.model",
                    "*.json",
                ],
            ),
        ]

    @classmethod
    def get_title(cls) -> str:
        return "Bria 3.2"

    def get_model_id(self) -> str:
        return "briaai/BRIA-3.2"

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.bria.pipeline_bria import BriaPipeline

        torch_dtype = available_torch_dtype()
        # Load the pipeline with reduced precision when available
        self._pipeline = await self.load_model(
            context=context,
            model_id=self.get_model_id(),
            model_class=BriaPipeline,
            torch_dtype=torch_dtype,
        )
        self._apply_precision_fixes()
        _enable_pytorch2_attention(self._pipeline)
        _apply_vae_optimizations(self._pipeline)

    def _apply_precision_fixes(self):
        """Apply Bria-specific precision requirements.

        BRIA's T5 text encoder is sensitive to precision: cast it to bfloat16 but
        keep the final dense layer in float32. The VAE is not supported in mixed
        precision, so it is kept in float32 when its shift factor is zero.
        """
        pipeline = self._pipeline
        if pipeline is None:
            return

        text_encoder = getattr(pipeline, "text_encoder", None)
        if text_encoder is not None:
            try:
                text_encoder.to(dtype=torch.bfloat16)
                for block in text_encoder.encoder.block:
                    block.layer[-1].DenseReluDense.wo.to(dtype=torch.float32)
            except Exception as e:
                log.warning("Failed to apply Bria text encoder precision fix: %s", e)

        vae = getattr(pipeline, "vae", None)
        if vae is not None:
            try:
                if getattr(vae.config, "shift_factor", None) == 0:
                    vae.to(dtype=torch.float32)
            except Exception as e:
                log.warning("Failed to apply Bria VAE precision fix: %s", e)

    async def move_to_device(self, device: str):
        if self._pipeline is not None:
            # Handle CPU offload case
            if self.enable_cpu_offload:
                # When moving to CPU, disable CPU offload and move all components to CPU
                if device == "cpu":
                    try:
                        move_pipeline_to_device(self._pipeline, device)
                    except torch.OutOfMemoryError as e:
                        raise ValueError(
                            "VRAM out of memory while moving Bria pipeline to device. "
                            "Enable 'CPU offload' in the advanced node properties or reduce image size/steps."
                        ) from e
                # When moving to GPU with CPU offload, re-enable CPU offload
                elif device.startswith("cuda") or device == "mps":
                    apply_cpu_offload_if_needed(
                        self._pipeline, method="model", device=device
                    )
            else:
                # Normal device movement without CPU offload
                try:
                    move_pipeline_to_device(self._pipeline, device)
                except torch.OutOfMemoryError as e:
                    raise ValueError(
                        "VRAM out of memory while moving Bria pipeline to device. "
                        "Try enabling 'CPU offload' in the advanced node properties, reduce image size, or lower steps."
                    ) from e

            if self.enable_attention_slicing and device != "cpu":
                self._pipeline.enable_attention_slicing()

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        # Set up the generator for reproducibility
        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        # Generate the image
        pipeline_kwargs = {
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt or None,
            "guidance_scale": self.guidance_scale,
            "num_inference_steps": self.num_inference_steps,
            "height": self.height,
            "width": self.width,
            "generator": generator,
            "max_sequence_length": self.max_sequence_length,
            "callback_on_step_end": pipeline_progress_callback(
                self.id, self.num_inference_steps, context
            ),
            "callback_on_step_end_tensor_inputs": ["latents"],
        }

        # Generate the image off the event loop
        pipeline = self._pipeline
        assert pipeline is not None

        def _run_pipeline_sync():
            with torch.inference_mode():
                return pipeline(**pipeline_kwargs)

        output = await asyncio.to_thread(_run_pipeline_sync)

        image = output.images[0]

        return await context.image_from_pil(image)

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return [
            "prompt",
            "height",
            "width",
            "seed",
        ]


class BriaFibo(HuggingFacePipelineNode):
    """
    Generates images from structured JSON prompts using Bria's FIBO model for precise visual control.
    image, generation, AI, text-to-image, bria, fibo, json, structured, control

    FIBO is trained exclusively on structured JSON captions (up to 1,000+ words)
    and is designed to understand and control visual parameters such as lighting,
    composition, color, and camera settings, enabling precise and reproducible
    outputs. With only 8 billion parameters it provides high image quality, strong
    prompt adherence and professional control.

    Note: FIBO will NOT work well with freeform text prompts. Provide a structured
    JSON prompt. Use the FIBO-VLM-prompt-to-JSON or FIBO-gemini-prompt-to-JSON
    helper models to convert a freeform description into structured JSON.

    The model is gated: accept the license at
    https://huggingface.co/briaai/FIBO and authenticate with your HF token.

    Use cases:
    - Generate images with precise, reproducible control over lighting and camera
    - Build pipelines that programmatically construct structured JSON prompts
    - Produce professional-quality images with fine-grained visual parameters
    """

    prompt: str = Field(
        default=_FIBO_DEFAULT_PROMPT,
        description=(
            "Structured JSON prompt describing the image. FIBO is trained on "
            "structured JSON captions and does not work well with freeform text."
        ),
    )
    negative_prompt: str = Field(
        default="",
        description="Describe what to avoid in the image (e.g., 'blurry, low quality').",
    )
    guidance_scale: float = Field(
        default=5.0,
        description="Prompt adherence strength. ~5 is typical for FIBO.",
        ge=0.0,
        le=30.0,
    )
    num_inference_steps: int = Field(
        default=50,
        description="Denoising steps. 30-50 is typical; more = better quality but slower.",
        ge=1,
        le=100,
    )
    height: int = Field(
        default=1024,
        description="Output image height in pixels. 1024 gives the best results.",
        ge=256,
        le=2048,
    )
    width: int = Field(
        default=1024,
        description="Output image width in pixels. 1024 gives the best results.",
        ge=256,
        le=2048,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    max_sequence_length: int = Field(
        default=3000,
        description="Maximum prompt length in tokens. FIBO supports long structured prompts.",
        ge=1,
        le=4096,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Offload model components to CPU to reduce VRAM usage.",
    )

    _pipeline: Any = None

    @classmethod
    def get_recommended_models(cls) -> list[HFTextToImage]:
        return [
            HFTextToImage(
                repo_id="briaai/FIBO",
                allow_patterns=[
                    "**/*.safetensors",
                    "**/*.json",
                    "**/*.txt",
                    "**/*.py",
                    "*.json",
                ],
            ),
        ]

    @classmethod
    def get_title(cls) -> str:
        return "Bria FIBO"

    def get_model_id(self) -> str:
        return "briaai/FIBO"

    async def preload_model(self, context: ProcessingContext):
        from diffusers import BriaFiboPipeline

        torch_dtype = available_torch_dtype()
        # FIBO requires trust_remote_code as it ships a custom pipeline.
        self._pipeline = await self.load_model(
            context=context,
            model_id=self.get_model_id(),
            model_class=BriaFiboPipeline,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )
        _enable_pytorch2_attention(self._pipeline)
        _apply_vae_optimizations(self._pipeline)

    async def move_to_device(self, device: str):
        if self._pipeline is None:
            return

        if self.enable_cpu_offload:
            # When moving to CPU, disable offload by moving everything to CPU.
            if device == "cpu":
                try:
                    move_pipeline_to_device(self._pipeline, device)
                except torch.OutOfMemoryError as e:
                    raise ValueError(
                        "VRAM out of memory while moving FIBO pipeline to device. "
                        "Reduce image size/steps."
                    ) from e
            elif device.startswith("cuda") or device == "mps":
                apply_cpu_offload_if_needed(
                    self._pipeline, method="model", device=device
                )
        else:
            try:
                move_pipeline_to_device(self._pipeline, device)
            except torch.OutOfMemoryError as e:
                raise ValueError(
                    "VRAM out of memory while moving FIBO pipeline to device. "
                    "Try enabling 'CPU offload' in the advanced node properties, "
                    "reduce image size, or lower steps."
                ) from e

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        # Set up the generator for reproducibility
        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        pipeline_kwargs = {
            "prompt": self.prompt,
            "guidance_scale": self.guidance_scale,
            "num_inference_steps": self.num_inference_steps,
            "height": self.height,
            "width": self.width,
            "generator": generator,
            "max_sequence_length": self.max_sequence_length,
            "callback_on_step_end": pipeline_progress_callback(
                self.id, self.num_inference_steps, context
            ),
            "callback_on_step_end_tensor_inputs": ["latents"],
        }
        # FIBO ignores negative prompts when guidance is disabled; only pass it
        # when it is set to avoid unnecessary encoding.
        if self.negative_prompt:
            pipeline_kwargs["negative_prompt"] = self.negative_prompt

        pipeline = self._pipeline
        assert pipeline is not None

        def _run_pipeline_sync():
            with torch.inference_mode():
                return pipeline(**pipeline_kwargs)

        output = await asyncio.to_thread(_run_pipeline_sync)

        image = output.images[0]

        return await context.image_from_pil(image)

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return [
            "prompt",
            "height",
            "width",
            "seed",
        ]


class QwenTextEncoderQuantization(str, Enum):
    NF4 = "nf4"
    NF8 = "nf8"
    FP16 = "fp16"


class QwenImage(HuggingFacePipelineNode):
    """
    Generates images from text prompts using Alibaba's Qwen-Image model.
    image, generation, AI, text-to-image, qwen, multilingual

    Use cases:
    - Generate high-quality images with strong multilingual prompt support
    - Create images with precise semantic understanding
    - Build production image generation systems
    """

    prompt: str = Field(
        default="A cat holding a sign that says hello world",
        description="Text description of the image to generate.",
    )
    negative_prompt: str = Field(
        default="",
        description="Describe what to avoid in the image (e.g., 'blurry, low quality').",
    )
    true_cfg_scale: float = Field(
        default=1.0,
        description="True CFG scale for enhanced prompt following.",
        ge=0.0,
        le=10.0,
    )
    num_inference_steps: int = Field(
        default=50,
        description="Denoising steps. 30-50 is typical.",
        ge=1,
        le=100,
    )
    height: int = Field(
        default=1024,
        description="Output image height in pixels.",
        ge=256,
        le=2048,
    )
    width: int = Field(
        default=1024,
        description="Output image width in pixels.",
        ge=256,
        le=2048,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )

    _pipeline: Any | None = None

    @classmethod
    def get_recommended_models(cls) -> list[HFQwenImage]:
        return [HFQwenImage(repo_id="Qwen/Qwen-Image")]

    @classmethod
    def get_title(cls) -> str:
        return "Qwen-Image"

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return [
            "prompt",
            "negative_prompt",
            "height",
            "width",
            "num_inference_steps",
        ]

    def get_model_id(self) -> str:
        return "Qwen/Qwen-Image"

    async def preload_model(self, context: ProcessingContext):
        await self._load_full_precision_pipeline(context)

    async def _load_full_precision_pipeline(self, context: ProcessingContext):
        from diffusers.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline

        log.info(f"Loading Qwen-Image pipeline from {self.get_model_id()}...")

        torch_dtype = available_torch_dtype()

        # Ensure model is present in cache
        if not await HF_FAST_CACHE.resolve(self.get_model_id(), "model_index.json"):
            raise ValueError(f"Model {self.get_model_id()} must be downloaded")

        self._pipeline = await self.load_model(
            context=context,
            model_class=QwenImagePipeline,
            model_id=self.get_model_id(),
            torch_dtype=torch_dtype,
            device="cpu",  # Load on CPU first, then move to GPU in workflow runner
        )
        assert self._pipeline is not None

        # Apply memory optimizations after loading
        _enable_pytorch2_attention(self._pipeline)
        _apply_vae_optimizations(self._pipeline)

    async def move_to_device(self, device: str):
        # The pipeline loads with `device="cpu"` and relies on this call to be
        # placed. A blanket `pass` here once ran a 20B model on the CPU while a
        # GPU sat idle next to it.
        if self._pipeline is not None:
            move_pipeline_to_device(self._pipeline, device)

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        # Set up the generator for reproducibility.
        # Use a CPU generator: it is valid for pipelines running on any device,
        # while a CUDA generator fails when the pipeline is still on CPU.
        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        # Generate the image
        pipeline_kwargs = {
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "true_cfg_scale": self.true_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "height": self.height,
            "width": self.width,
            "generator": generator,
            "callback_on_step_end": pipeline_progress_callback(
                self.id, self.num_inference_steps, context
            ),
            "callback_on_step_end_tensor_inputs": ["latents"],
        }

        # Generate the image off the event loop
        def _run_pipeline_sync():
            with torch.inference_mode():
                return self._pipeline(**pipeline_kwargs)  # type: ignore

        output = await asyncio.to_thread(_run_pipeline_sync)

        image = output.images[0]

        return await context.image_from_pil(image)

    def required_inputs(self):
        """Return list of required inputs that must be connected."""
        return []  # No required inputs - IP adapter image is optional


class FluxControl(HuggingFacePipelineNode):
    """
    Generates images using FLUX Control models with depth or other control guidance.
    image, generation, AI, text-to-image, flux, control, depth, guidance

    Use cases:
    - Generate images with depth-based control guidance
    - Create images following structural guidance from control images
    - High-quality controlled generation with FLUX models
    - Depth-aware image generation
    """

    model: HFControlNetFlux = Field(
        default=HFControlNetFlux(repo_id="black-forest-labs/FLUX.1-Depth-dev"),
        description="The FLUX Control model to use for controlled image generation.",
    )
    prompt: str = Field(
        default="A robot made of exotic candies and chocolates of different kinds. The background is filled with confetti and celebratory gifts.",
        description="A text prompt describing the desired image.",
    )
    control_image: ImageRef = Field(
        default=ImageRef(),
        description="The control image to guide the generation process.",
    )
    guidance_scale: float = Field(
        default=10.0,
        description="The scale for classifier-free guidance.",
        ge=0.0,
        le=30.0,
    )
    width: int = Field(
        default=1024, description="The width of the generated image.", ge=64, le=2048
    )
    height: int = Field(
        default=1024, description="The height of the generated image.", ge=64, le=2048
    )
    num_inference_steps: int = Field(
        default=30,
        description="The number of denoising steps.",
        ge=1,
        le=100,
    )
    seed: int = Field(
        default=-1,
        description="Seed for the random number generator. Use -1 for a random seed.",
        ge=-1,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Enable CPU offload to reduce VRAM usage.",
    )
    _pipeline: Any = None

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return [
            "model",
            "prompt",
            "control_image",
            "height",
            "width",
            "guidance_scale",
            "seed",
        ]

    @classmethod
    def get_recommended_models(cls) -> list[HFControlNetFlux]:
        return [
            HFControlNetFlux(repo_id="black-forest-labs/FLUX.1-Depth-dev"),
            HFControlNetFlux(repo_id="black-forest-labs/FLUX.1-Canny-dev"),
        ]

    @classmethod
    def get_title(cls) -> str:
        return "Flux Control"

    def get_model_id(self) -> str:
        return self.model.repo_id or "black-forest-labs/FLUX.1-Depth-dev"

    def required_inputs(self):
        return ["control_image"]

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.flux.pipeline_flux_control import FluxControlPipeline

        hf_token = await context.get_secret("HF_TOKEN")
        if not hf_token:
            model_url = f"https://huggingface.co/{self.get_model_id()}"
            raise ValueError(
                f"Flux Control is a gated model, please set the HF_TOKEN in Nodetool settings and accept the terms of use for the model: {model_url}"
            )

        torch_dtype = torch.bfloat16
        model_id = self.get_model_id()
        path = self.model.path if self.model.repo_id else None

        log.info("Loading FLUX Control pipeline from %s", model_id)
        if not await HF_FAST_CACHE.resolve(model_id, "model_index.json"):
            raise ValueError(f"Model {model_id} must be downloaded")

        self._pipeline = await self.load_model(
            context=context,
            model_class=FluxControlPipeline,
            model_id=model_id,
            path=path,
            torch_dtype=torch_dtype,
            device="cpu",
            token=hf_token,
            local_files_only=True,
        )

        _enable_pytorch2_attention(self._pipeline)
        _apply_vae_optimizations(self._pipeline)
        if self._pipeline is not None and self.enable_cpu_offload:
            from nodetool.huggingface.memory_utils import apply_cpu_offload_if_needed

            apply_cpu_offload_if_needed(self._pipeline, method="sequential")

    async def move_to_device(self, device: str):
        if self._pipeline is not None:
            # If CPU offload is enabled, we need to handle device movement differently
            if self.enable_cpu_offload:
                # When moving to CPU, disable CPU offload and move all components to CPU
                if device == "cpu":
                    try:
                        move_pipeline_to_device(self._pipeline, device)
                    except torch.OutOfMemoryError as e:
                        raise ValueError(
                            "VRAM out of memory while moving Flux Control to device. "
                            "Enable 'CPU offload' in the advanced node properties or reduce image size."
                        ) from e
                # When moving to GPU with CPU offload, re-enable CPU offload
                elif device.startswith("cuda") or device == "mps":
                    from nodetool.huggingface.memory_utils import (
                        apply_cpu_offload_if_needed,
                    )

                    apply_cpu_offload_if_needed(
                        self._pipeline, method="sequential", device=device
                    )
            else:
                # Normal device movement without CPU offload
                try:
                    move_pipeline_to_device(self._pipeline, device)
                except torch.OutOfMemoryError as e:
                    raise ValueError(
                        "VRAM out of memory while moving Flux Control to device. "
                        "Enable 'CPU offload' in the advanced node properties or reduce image size."
                    ) from e

            _apply_vae_optimizations(self._pipeline)

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        log_memory(f"FluxControl.process START ({self.width}x{self.height})")

        # Set up the generator for reproducibility
        generator = torch.Generator(device=context.device)
        if self.seed != -1:
            generator = generator.manual_seed(self.seed)

        # Load and preprocess control image
        control_image = await context.image_to_pil(self.control_image)

        # Run GC before inference to free any unused memory
        run_gc("Before FluxControl inference", log_before_after=True)

        # Prepare kwargs for the pipeline
        kwargs = {
            "prompt": self.prompt,
            "control_image": control_image,
            "height": self.height,
            "width": self.width,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "generator": generator,
            "callback_on_step_end": pipeline_progress_callback(
                self.id, self.num_inference_steps, context
            ),
        }

        try:
            output = await self.run_pipeline_in_thread(**kwargs)
        except torch.OutOfMemoryError as e:
            run_gc("After FluxControl OOM error")
            raise ValueError(
                "VRAM out of memory while running Flux Control. "
                "Enable 'CPU offload' in the advanced node properties (if available), "
                "or reduce image size/steps."
            ) from e

        log_memory("FluxControl inference completed")

        image = output.images[0]

        # Run GC after inference to clean up intermediate tensors
        run_gc("After FluxControl inference", log_before_after=True)

        return await context.image_from_pil(image)


# Broad allow-patterns for multi-folder diffusers repos (configs + weights).
_DIFFUSERS_REPO_ALLOW_PATTERNS = [
    "**/*.safetensors",
    "**/*.json",
    "**/*.txt",
    "**/*.model",
    "*.json",
]


class Flux2(HuggingFacePipelineNode):
    """
    Generates images from text prompts using Black Forest Labs' FLUX.2 model.
    image, generation, AI, text-to-image, flux, flux2

    Use cases:
    - Generate high-fidelity images from detailed text prompts
    - Produce photorealistic and artistic imagery with the FLUX.2 architecture
    - Create assets for design, marketing, and creative work
    - Build production text-to-image systems
    """

    model: HFTextToImage = Field(
        default=HFTextToImage(repo_id="black-forest-labs/FLUX.2-dev"),
        description="The FLUX.2 model to use for image generation.",
    )
    prompt: str = Field(
        default="A cat holding a sign that says hello world",
        description="Text description of the image to generate.",
    )
    width: int = Field(
        default=1024, description="Output image width in pixels.", ge=256, le=2048
    )
    height: int = Field(
        default=1024, description="Output image height in pixels.", ge=256, le=2048
    )
    num_inference_steps: int = Field(
        default=50,
        description="Denoising steps. More steps = higher quality, slower generation.",
        ge=1,
        le=100,
    )
    guidance_scale: float = Field(
        default=4.0,
        description="How strongly to follow the prompt. 2.5-4.0 is typical.",
        ge=0.0,
        le=20.0,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Offload model components to CPU to reduce VRAM usage.",
    )

    _pipeline: Any = None

    @classmethod
    def get_recommended_models(cls) -> list[HuggingFaceModel]:
        return [
            HFTextToImage(
                repo_id="black-forest-labs/FLUX.2-dev",
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
        ]

    @classmethod
    def get_title(cls) -> str:
        return "FLUX.2"

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return ["model", "prompt", "width", "height", "num_inference_steps"]

    def get_model_id(self) -> str:
        return self.model.repo_id or "black-forest-labs/FLUX.2-dev"

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.flux2.pipeline_flux2 import Flux2Pipeline

        if not await HF_FAST_CACHE.resolve(self.get_model_id(), "model_index.json"):
            raise ValueError(
                f"Model {self.get_model_id()} must be downloaded first from the recommended models"
            )

        self._pipeline = await self.load_model(
            context=context,
            model_class=Flux2Pipeline,
            model_id=self.get_model_id(),
            torch_dtype=available_torch_dtype(),
            device="cpu",
            local_files_only=True,
        )
        maybe_enable_cpu_offload(self._pipeline, self.enable_cpu_offload)

    async def move_to_device(self, device: str):
        # On MPS we skip offload and load fully onto the device, so move here.
        if self._pipeline is not None and (
            not self.enable_cpu_offload or is_mps_device()
        ):
            move_pipeline_to_device(self._pipeline, device)

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        output = await self.run_pipeline_in_thread(
            prompt=self.prompt,
            height=self.height,
            width=self.width,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            generator=generator,
            callback_on_step_end=pipeline_progress_callback(
                self.id, self.num_inference_steps, context
            ),
            callback_on_step_end_tensor_inputs=["latents"],
        )
        image = output.images[0]
        run_gc("After FLUX.2 inference", log_before_after=False)
        return await context.image_from_pil(image)


class Flux2Klein(HuggingFacePipelineNode):
    """
    Generates images from text prompts using Black Forest Labs' FLUX.2 Klein model.
    image, generation, AI, text-to-image, flux, flux2, klein

    Use cases:
    - Generate images with the open-weight FLUX.2 Klein variant
    - Fast, interactive text-to-image generation
    - Create artwork and design assets
    - Prototype image generation workflows
    """

    model: HFTextToImage = Field(
        default=HFTextToImage(repo_id="black-forest-labs/FLUX.2-klein-base-9B"),
        description="The FLUX.2 Klein model to use for image generation.",
    )
    prompt: str = Field(
        default="A cat holding a sign that says hello world",
        description="Text description of the image to generate.",
    )
    width: int = Field(
        default=1024, description="Output image width in pixels.", ge=256, le=2048
    )
    height: int = Field(
        default=1024, description="Output image height in pixels.", ge=256, le=2048
    )
    num_inference_steps: int = Field(
        default=50,
        description="Denoising steps. More steps = higher quality, slower generation.",
        ge=1,
        le=100,
    )
    guidance_scale: float = Field(
        default=4.0,
        description="How strongly to follow the prompt. Ignored for step-distilled variants.",
        ge=0.0,
        le=20.0,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Offload model components to CPU to reduce VRAM usage.",
    )

    _pipeline: Any = None

    @classmethod
    def get_recommended_models(cls) -> list[HuggingFaceModel]:
        return [
            HFTextToImage(
                repo_id="black-forest-labs/FLUX.2-klein-base-9B",
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
            # Step-distilled variants: 4 steps, guidance is ignored.
            HFTextToImage(
                repo_id="black-forest-labs/FLUX.2-klein-9B",
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
            HFTextToImage(
                repo_id="black-forest-labs/FLUX.2-klein-4B",
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
            HFTextToImage(
                repo_id="black-forest-labs/FLUX.2-klein-base-4B",
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
        ]

    @classmethod
    def get_title(cls) -> str:
        return "FLUX.2 Klein"

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return ["model", "prompt", "width", "height", "num_inference_steps"]

    def get_model_id(self) -> str:
        return self.model.repo_id or "black-forest-labs/FLUX.2-klein-base-9B"

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline

        if not await HF_FAST_CACHE.resolve(self.get_model_id(), "model_index.json"):
            raise ValueError(
                f"Model {self.get_model_id()} must be downloaded first from the recommended models"
            )

        self._pipeline = await self.load_model(
            context=context,
            model_class=Flux2KleinPipeline,
            model_id=self.get_model_id(),
            torch_dtype=available_torch_dtype(),
            device="cpu",
            local_files_only=True,
        )
        maybe_enable_cpu_offload(self._pipeline, self.enable_cpu_offload)

    async def move_to_device(self, device: str):
        # On MPS we skip offload and load fully onto the device, so move here.
        if self._pipeline is not None and (
            not self.enable_cpu_offload or is_mps_device()
        ):
            move_pipeline_to_device(self._pipeline, device)

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        output = await self.run_pipeline_in_thread(
            prompt=self.prompt,
            height=self.height,
            width=self.width,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            generator=generator,
            callback_on_step_end=pipeline_progress_callback(
                self.id, self.num_inference_steps, context
            ),
            callback_on_step_end_tensor_inputs=["latents"],
        )
        image = output.images[0]
        run_gc("After FLUX.2 Klein inference", log_before_after=False)
        return await context.image_from_pil(image)


class GlmImage(HuggingFacePipelineNode):
    """
    Generates images from text prompts using Zhipu AI's GLM-Image model.
    image, generation, AI, text-to-image, glm, text-rendering

    Use cases:
    - Generate knowledge-intensive images with accurate text rendering
    - Produce magazine-style layouts and infographics
    - Create high-detail imagery from descriptive prompts
    - Build multilingual image generation systems
    """

    model: HFTextToImage = Field(
        default=HFTextToImage(repo_id="zai-org/GLM-Image"),
        description="The GLM-Image model to use for image generation.",
    )
    prompt: str = Field(
        default="A photo of an astronaut riding a horse on mars",
        description="Text description of the image to generate.",
    )
    width: int = Field(
        default=1024,
        description="Output image width in pixels. Should be a multiple of 32.",
        ge=256,
        le=2048,
    )
    height: int = Field(
        default=1024,
        description="Output image height in pixels. Should be a multiple of 32.",
        ge=256,
        le=2048,
    )
    num_inference_steps: int = Field(
        default=30,
        description="Denoising steps for the diffusion decoder. 30 is recommended.",
        ge=1,
        le=100,
    )
    guidance_scale: float = Field(
        default=1.5,
        description="How strongly to follow the prompt. 1.5 is recommended.",
        ge=0.0,
        le=20.0,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Offload model components to CPU to reduce VRAM usage.",
    )

    _pipeline: Any = None

    @classmethod
    def get_recommended_models(cls) -> list[HuggingFaceModel]:
        return [
            HFTextToImage(
                repo_id="zai-org/GLM-Image",
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
        ]

    @classmethod
    def get_title(cls) -> str:
        return "GLM-Image"

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return ["model", "prompt", "width", "height", "num_inference_steps"]

    def get_model_id(self) -> str:
        return self.model.repo_id or "zai-org/GLM-Image"

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.glm_image.pipeline_glm_image import GlmImagePipeline

        if not await HF_FAST_CACHE.resolve(self.get_model_id(), "model_index.json"):
            raise ValueError(
                f"Model {self.get_model_id()} must be downloaded first from the recommended models"
            )

        self._pipeline = await self.load_model(
            context=context,
            model_class=GlmImagePipeline,
            model_id=self.get_model_id(),
            torch_dtype=available_torch_dtype(),
            device="cpu",
            local_files_only=True,
        )
        maybe_enable_cpu_offload(self._pipeline, self.enable_cpu_offload)

    async def move_to_device(self, device: str):
        # On MPS we skip offload and load fully onto the device, so move here.
        if self._pipeline is not None and (
            not self.enable_cpu_offload or is_mps_device()
        ):
            move_pipeline_to_device(self._pipeline, device)

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        output = await self.run_pipeline_in_thread(
            prompt=self.prompt,
            height=self.height,
            width=self.width,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            generator=generator,
            callback_on_step_end=pipeline_progress_callback(
                self.id, self.num_inference_steps, context
            ),
            callback_on_step_end_tensor_inputs=["latents"],
        )
        image = output.images[0]
        run_gc("After GLM-Image inference", log_before_after=False)
        return await context.image_from_pil(image)


class QwenLayeredResolution(str, Enum):
    """Resolution buckets QwenImageLayeredPipeline accepts."""

    RES_640 = "640"
    RES_1024 = "1024"


def _describe_pipeline_images(images: Any) -> str:
    """Name the shape a pipeline returned, for an error message."""
    if isinstance(images, (list, tuple)):
        inner = ", ".join(_describe_pipeline_images(item) for item in images)
        return f"[{inner}]"
    return type(images).__name__


class QwenImageLayered(HuggingFacePipelineNode):
    """
    Decomposes an image into separate RGBA layers using Qwen-Image-Layered.
    image, layers, decomposition, AI, qwen, transparent

    Use cases:
    - Split an image into independently editable layers
    - Extract transparent foregrounds from a background
    - Produce compositable graphics for design workflows
    - Isolate an object so it can be moved, resized, or recolored
    """

    model: HFTextToImage = Field(
        default=HFTextToImage(repo_id="Qwen/Qwen-Image-Layered"),
        description="The Qwen-Image-Layered model to use.",
    )
    image: ImageRef = Field(
        default=ImageRef(),
        description="The image to decompose into layers.",
    )
    prompt: str = Field(
        default="",
        description="Caption of the image. Leave empty to let the model caption it.",
    )
    negative_prompt: str = Field(
        default=" ",
        description="Describe what to avoid in the generated layers.",
    )
    layers: int = Field(
        default=4,
        description="Number of layers to decompose the image into.",
        ge=1,
        le=8,
    )
    resolution: QwenLayeredResolution = Field(
        default=QwenLayeredResolution.RES_640,
        description="Working resolution bucket. The pipeline accepts 640 or 1024.",
    )
    true_cfg_scale: float = Field(
        default=4.0,
        description="True CFG scale for enhanced prompt following.",
        ge=0.0,
        le=10.0,
    )
    num_inference_steps: int = Field(
        default=50,
        description="Denoising steps. 30-50 is typical.",
        ge=1,
        le=100,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Offload model components to CPU to reduce VRAM usage.",
    )

    _pipeline: Any = None

    @field_validator("resolution", mode="before")
    @classmethod
    def _coerce_resolution(cls, value: Any) -> Any:
        # Workflows saved before this was an enum carry the plain number.
        return str(value) if isinstance(value, int) else value

    @classmethod
    def get_recommended_models(cls) -> list[HuggingFaceModel]:
        return [
            HFTextToImage(
                repo_id="Qwen/Qwen-Image-Layered",
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
        ]

    @classmethod
    def get_title(cls) -> str:
        return "Qwen-Image-Layered"

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return ["model", "image", "layers", "resolution", "num_inference_steps"]

    def get_model_id(self) -> str:
        return self.model.repo_id or "Qwen/Qwen-Image-Layered"

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.qwenimage.pipeline_qwenimage_layered import (
            QwenImageLayeredPipeline,
        )

        if not await HF_FAST_CACHE.resolve(self.get_model_id(), "model_index.json"):
            raise ValueError(
                f"Model {self.get_model_id()} must be downloaded first from the recommended models"
            )

        self._pipeline = await self.load_model(
            context=context,
            model_class=QwenImageLayeredPipeline,
            model_id=self.get_model_id(),
            torch_dtype=available_torch_dtype(),
            device="cpu",
            local_files_only=True,
        )
        maybe_enable_cpu_offload(self._pipeline, self.enable_cpu_offload)

    async def move_to_device(self, device: str):
        # On MPS we skip offload and load fully onto the device, so move here.
        if self._pipeline is not None and (
            not self.enable_cpu_offload or is_mps_device()
        ):
            move_pipeline_to_device(self._pipeline, device)

    @staticmethod
    def _layers_from_output(output: Any) -> list[Any]:
        """Read the per-layer images out of a QwenImagePipelineOutput.

        The pipeline returns one entry per batch item, each entry a list of
        per-layer RGBA images. Anything else means the run produced nothing
        usable, which must be reported instead of reaching PIL as None.
        """
        images = getattr(output, "images", output)
        batch = images[0] if isinstance(images, (list, tuple)) and images else None
        layers = list(batch) if isinstance(batch, (list, tuple)) else [batch]
        if not layers or any(getattr(layer, "size", None) is None for layer in layers):
            raise ValueError(
                "Qwen-Image-Layered returned no usable layer images: "
                f"{_describe_pipeline_images(images)}"
            )
        return layers

    async def process(self, context: ProcessingContext) -> list[ImageRef]:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")
        if self.image.is_empty():
            raise ValueError(
                "Qwen-Image-Layered requires an input image to decompose into layers."
            )

        input_image = await context.image_to_pil(self.image)
        input_image = input_image.convert("RGBA")

        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        output = await self.run_pipeline_in_thread(
            image=input_image,
            prompt=self.prompt,
            negative_prompt=self.negative_prompt,
            layers=self.layers,
            resolution=int(self.resolution.value),
            true_cfg_scale=self.true_cfg_scale,
            num_inference_steps=self.num_inference_steps,
            generator=generator,
            callback_on_step_end=pipeline_progress_callback(
                self.id, self.num_inference_steps, context
            ),
            callback_on_step_end_tensor_inputs=["latents"],
        )
        layers = self._layers_from_output(output)
        run_gc("After Qwen-Image-Layered inference", log_before_after=False)
        return [await context.image_from_pil(layer) for layer in layers]


class Kandinsky5Image(HuggingFacePipelineNode):
    """
    Generates images from text prompts using Kandinsky 5.0 Image Lite.
    image, generation, AI, text-to-image, kandinsky

    Use cases:
    - Generate high-quality images from text descriptions
    - Produce artwork with strong bilingual (incl. Russian) understanding
    - Create assets for creative and commercial projects
    - Build lightweight image generation systems
    """

    model: HFTextToImage = Field(
        default=HFTextToImage(
            repo_id="kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers"
        ),
        description="The Kandinsky 5.0 image model to use.",
    )
    prompt: str = Field(
        default="A cat and a dog baking a cake together in a kitchen.",
        description="Text description of the image to generate.",
    )
    negative_prompt: str = Field(
        default="",
        description="Describe what to avoid in the image.",
    )
    width: int = Field(
        default=1024, description="Output image width in pixels.", ge=256, le=2048
    )
    height: int = Field(
        default=1024, description="Output image height in pixels.", ge=256, le=2048
    )
    num_inference_steps: int = Field(
        default=50,
        description="Denoising steps. 50 is typical; distilled checkpoints use fewer.",
        ge=1,
        le=100,
    )
    guidance_scale: float = Field(
        default=3.5,
        description="How strongly to follow the prompt. Use 1.0 for distilled checkpoints.",
        ge=0.0,
        le=20.0,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Offload model components to CPU to reduce VRAM usage.",
    )

    _pipeline: Any = None

    @classmethod
    def get_recommended_models(cls) -> list[HuggingFaceModel]:
        return [
            # SFT: highest generation quality.
            HFTextToImage(
                repo_id="kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers",
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
            # Pretrain: base model for research and fine-tuning.
            HFTextToImage(
                repo_id="kandinskylab/Kandinsky-5.0-T2I-Lite-pretrain-Diffusers",
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
        ]

    @classmethod
    def get_title(cls) -> str:
        return "Kandinsky 5.0 Image"

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return ["model", "prompt", "width", "height", "num_inference_steps"]

    def get_model_id(self) -> str:
        return self.model.repo_id or "kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers"

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.kandinsky5.pipeline_kandinsky_t2i import (
            Kandinsky5T2IPipeline,
        )

        if not await HF_FAST_CACHE.resolve(self.get_model_id(), "model_index.json"):
            raise ValueError(
                f"Model {self.get_model_id()} must be downloaded first from the recommended models"
            )

        self._pipeline = await self.load_model(
            context=context,
            model_class=Kandinsky5T2IPipeline,
            model_id=self.get_model_id(),
            torch_dtype=available_torch_dtype(),
            device="cpu",
            local_files_only=True,
        )
        maybe_enable_cpu_offload(self._pipeline, self.enable_cpu_offload)

    async def move_to_device(self, device: str):
        # On MPS we skip offload and load fully onto the device, so move here.
        if self._pipeline is not None and (
            not self.enable_cpu_offload or is_mps_device()
        ):
            move_pipeline_to_device(self._pipeline, device)

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        output = await self.run_pipeline_in_thread(
            prompt=self.prompt,
            negative_prompt=self.negative_prompt,
            height=self.height,
            width=self.width,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            generator=generator,
            callback_on_step_end=pipeline_progress_callback(
                self.id, self.num_inference_steps, context
            ),
            callback_on_step_end_tensor_inputs=["latents"],
        )
        # Kandinsky output exposes generated images under .images/.image/.frames.
        images = (
            getattr(output, "images", None)
            or getattr(output, "image", None)
            or getattr(output, "frames", None)
        )
        if images is None:
            raise ValueError("Kandinsky pipeline returned no images")
        image = images[0]
        if isinstance(image, (list, tuple)):
            image = image[0]
        run_gc("After Kandinsky 5.0 Image inference", log_before_after=False)
        return await context.image_from_pil(image)


Z_IMAGE_TURBO_REPO_ID = "Tongyi-MAI/Z-Image-Turbo"


def z_image_recommended_models(model_type: type[HuggingFaceModel]) -> list[Any]:
    return [
        # Turbo: 8-step distilled, runs without classifier-free guidance.
        model_type(
            repo_id=Z_IMAGE_TURBO_REPO_ID,
            allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
        ),
        # Base: undistilled foundation model, uses guidance and negative prompts.
        model_type(
            repo_id="Tongyi-MAI/Z-Image",
            allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
        ),
    ]


class ZImage(HuggingFacePipelineNode):
    """
    Generates images from text prompts using Tongyi-MAI's Z-Image models.
    image, generation, AI, text-to-image, z-image, turbo, text-rendering

    Use cases:
    - Generate photorealistic images in a few steps with Z-Image-Turbo
    - Render bilingual (English and Chinese) text inside images
    - Run high-quality text-to-image on consumer GPUs (6B parameters)
    - Use the undistilled Z-Image base model with negative prompts
    """

    model: HFTextToImage = Field(
        default=HFTextToImage(repo_id=Z_IMAGE_TURBO_REPO_ID),
        description="The Z-Image model to use for image generation.",
    )
    prompt: str = Field(
        default="A cat holding a sign that says hello world",
        description="Text description of the image to generate.",
    )
    negative_prompt: str = Field(
        default="",
        description="Describe what to avoid in the image. Only used when guidance_scale is above 1.",
    )
    width: int = Field(
        default=1024,
        description="Output image width in pixels. Should be a multiple of 16.",
        ge=256,
        le=2048,
    )
    height: int = Field(
        default=1024,
        description="Output image height in pixels. Should be a multiple of 16.",
        ge=256,
        le=2048,
    )
    num_inference_steps: int = Field(
        default=9,
        description="Denoising steps. 9 for Z-Image-Turbo, 28 to 50 for the Z-Image base model.",
        ge=1,
        le=100,
    )
    guidance_scale: float = Field(
        default=0.0,
        description="How strongly to follow the prompt. 0 for Z-Image-Turbo, 3 to 5 for the Z-Image base model.",
        ge=0.0,
        le=20.0,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Offload model components to CPU to reduce VRAM usage.",
    )

    _pipeline: Any = None

    @classmethod
    def get_recommended_models(cls) -> list[HuggingFaceModel]:
        return z_image_recommended_models(HFTextToImage)

    @classmethod
    def get_title(cls) -> str:
        return "Z-Image"

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return ["model", "prompt", "width", "height", "num_inference_steps"]

    def get_model_id(self) -> str:
        return self.model.repo_id or Z_IMAGE_TURBO_REPO_ID

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline

        if not await HF_FAST_CACHE.resolve(self.get_model_id(), "model_index.json"):
            raise ValueError(
                f"Model {self.get_model_id()} must be downloaded first from the recommended models"
            )

        self._pipeline = await self.load_model(
            context=context,
            model_class=ZImagePipeline,
            model_id=self.get_model_id(),
            torch_dtype=available_torch_dtype(),
            device="cpu",
            local_files_only=True,
        )
        maybe_enable_cpu_offload(self._pipeline, self.enable_cpu_offload)

    async def move_to_device(self, device: str):
        # On MPS we skip offload and load fully onto the device, so move here.
        if self._pipeline is not None and (
            not self.enable_cpu_offload or is_mps_device()
        ):
            move_pipeline_to_device(self._pipeline, device)

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        # ZImagePipeline rejects sizes off its 16 px grid instead of snapping.
        output = await self.run_pipeline_in_thread(
            prompt=self.prompt,
            negative_prompt=self.negative_prompt or None,
            height=self.height // 16 * 16,
            width=self.width // 16 * 16,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            generator=generator,
            callback_on_step_end=pipeline_progress_callback(
                self.id, self.num_inference_steps, context
            ),
            callback_on_step_end_tensor_inputs=["latents"],
        )
        image = output.images[0]
        run_gc("After Z-Image inference", log_before_after=False)
        return await context.image_from_pil(image)


LONGCAT_IMAGE_REPO_ID = "meituan-longcat/LongCat-Image"


class LongCatImage(HuggingFacePipelineNode):
    """
    Generates images from text prompts using Meituan's LongCat-Image model.
    image, generation, AI, text-to-image, longcat, text-rendering, bilingual

    Use cases:
    - Generate photorealistic images from English or Chinese prompts
    - Render accurate Chinese and English text inside images
    - Expand short prompts automatically with the built-in prompt rewriter
    - Run a 6B parameter image model on a single GPU
    """

    model: HFTextToImage = Field(
        default=HFTextToImage(repo_id=LONGCAT_IMAGE_REPO_ID),
        description="The LongCat-Image model to use for image generation.",
    )
    prompt: str = Field(
        default="A cat holding a sign that says hello world",
        description="Text description of the image to generate.",
    )
    negative_prompt: str = Field(
        default="",
        description="Describe what to avoid in the image.",
    )
    width: int = Field(
        default=1344,
        description="Output image width in pixels. Should be a multiple of 16.",
        ge=256,
        le=2048,
    )
    height: int = Field(
        default=768,
        description="Output image height in pixels. Should be a multiple of 16.",
        ge=256,
        le=2048,
    )
    num_inference_steps: int = Field(
        default=50,
        description="Denoising steps. More steps = higher quality, slower generation.",
        ge=1,
        le=100,
    )
    guidance_scale: float = Field(
        default=4.5,
        description="How strongly to follow the prompt. 4.5 is recommended.",
        ge=1.0,
        le=20.0,
    )
    enable_prompt_rewrite: bool = Field(
        default=True,
        description="Let the model's text encoder expand the prompt before generation.",
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Offload model components to CPU to reduce VRAM usage.",
    )

    _pipeline: Any = None

    @classmethod
    def get_recommended_models(cls) -> list[HuggingFaceModel]:
        return [
            HFTextToImage(
                repo_id=LONGCAT_IMAGE_REPO_ID,
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
            # Dev: mid-training checkpoint intended for fine-tuning.
            HFTextToImage(
                repo_id="meituan-longcat/LongCat-Image-Dev",
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
        ]

    @classmethod
    def get_title(cls) -> str:
        return "LongCat-Image"

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return ["model", "prompt", "width", "height", "num_inference_steps"]

    def get_model_id(self) -> str:
        return self.model.repo_id or LONGCAT_IMAGE_REPO_ID

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.longcat_image.pipeline_longcat_image import (
            LongCatImagePipeline,
        )

        if not await HF_FAST_CACHE.resolve(self.get_model_id(), "model_index.json"):
            raise ValueError(
                f"Model {self.get_model_id()} must be downloaded first from the recommended models"
            )

        self._pipeline = await self.load_model(
            context=context,
            model_class=LongCatImagePipeline,
            model_id=self.get_model_id(),
            torch_dtype=available_torch_dtype(),
            device="cpu",
            local_files_only=True,
        )
        maybe_enable_cpu_offload(self._pipeline, self.enable_cpu_offload)

    async def move_to_device(self, device: str):
        # On MPS we skip offload and load fully onto the device, so move here.
        if self._pipeline is not None and (
            not self.enable_cpu_offload or is_mps_device()
        ):
            move_pipeline_to_device(self._pipeline, device)

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        # LongCatImagePipeline takes no step callback, so no per-step progress.
        output = await self.run_pipeline_in_thread(
            prompt=self.prompt,
            negative_prompt=self.negative_prompt or None,
            height=self.height,
            width=self.width,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            enable_prompt_rewrite=self.enable_prompt_rewrite,
            generator=generator,
        )
        image = output.images[0]
        run_gc("After LongCat-Image inference", log_before_after=False)
        return await context.image_from_pil(image)


QWEN_IMAGE_21_REPO_ID = "Qwen/Qwen-Image-2.1"
QWEN_IMAGE_21_TURBO_REPO_ID = "Qwen/Qwen-Image-2.1-Turbo"


class QwenImage21(HuggingFacePipelineNode):
    """
    Generates or edits images from a prompt and optional reference images using Qwen-Image 2.1.
    image, generation, editing, AI, text-to-image, image-to-image, qwen, text-rendering

    Use cases:
    - Render posters, slides and infographics with long, legible text
    - Edit a photo with a text instruction by passing it as a reference image
    - Combine several reference images into one composition
    - Generate in 8 steps with Qwen-Image 2.1 Turbo

    **Note:** Both checkpoints ship their own sampling schedule, which sets the
    number of steps. `num_inference_steps` only applies to a model without one.
    Qwen Research License.
    """

    model: HFTextToImage = Field(
        default=HFTextToImage(repo_id=QWEN_IMAGE_21_TURBO_REPO_ID),
        description="The Qwen-Image 2.1 model to use.",
    )
    prompt: str = Field(
        default="A cat holding a sign that says hello world",
        description="Text description of the image to generate, or the edit to apply to the reference images.",
    )
    images: list[ImageRef] = Field(
        default=[],
        description="Optional reference images. Leave empty for text-to-image; add one or more to edit or combine them.",
    )
    negative_prompt: str = Field(
        default="",
        description="Describe what to avoid. Only used when true_cfg_scale is above 1.",
    )
    width: int = Field(
        default=0,
        description="Output width in pixels. 0 derives it from output_resolution and the first reference image.",
        ge=0,
        le=3072,
    )
    height: int = Field(
        default=0,
        description="Output height in pixels. 0 derives it from output_resolution and the first reference image.",
        ge=0,
        le=3072,
    )
    output_resolution: int = Field(
        default=2048,
        description="Target side length used when width or height is 0, and to resize reference images.",
        ge=512,
        le=3072,
    )
    num_inference_steps: int = Field(
        default=40,
        description="Denoising steps for a model without its own schedule. Both official checkpoints ignore it.",
        ge=1,
        le=100,
    )
    true_cfg_scale: float = Field(
        default=1.0,
        description="Classifier-free guidance. Qwen-Image 2.1 is sampled without guidance (1.0).",
        ge=1.0,
        le=10.0,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Offload model components to CPU to reduce VRAM usage.",
    )

    _pipeline: Any = None

    @classmethod
    def get_recommended_models(cls) -> list[HuggingFaceModel]:
        return [
            HFTextToImage(
                repo_id=QWEN_IMAGE_21_TURBO_REPO_ID,
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
            HFTextToImage(
                repo_id=QWEN_IMAGE_21_REPO_ID,
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
        ]

    @classmethod
    def get_title(cls) -> str:
        return "Qwen-Image 2.1"

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return ["model", "prompt", "images", "width", "height"]

    def get_model_id(self) -> str:
        return self.model.repo_id or QWEN_IMAGE_21_TURBO_REPO_ID

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import (
            QwenImage21Pipeline,
        )

        if not await HF_FAST_CACHE.resolve(self.get_model_id(), "model_index.json"):
            raise ValueError(
                f"Model {self.get_model_id()} must be downloaded first from the recommended models"
            )

        self._pipeline = await self.load_model(
            context=context,
            model_class=QwenImage21Pipeline,
            model_id=self.get_model_id(),
            torch_dtype=available_torch_dtype(),
            device="cpu",
            local_files_only=True,
        )
        maybe_enable_cpu_offload(self._pipeline, self.enable_cpu_offload)

    async def move_to_device(self, device: str):
        # On MPS we skip offload and load fully onto the device, so move here.
        if self._pipeline is not None and (
            not self.enable_cpu_offload or is_mps_device()
        ):
            move_pipeline_to_device(self._pipeline, device)

    def _step_count(self) -> int:
        """Steps the pipeline will run: its configured schedule wins over the field."""
        config = getattr(self._pipeline, "config", None)
        sample_sigmas = getattr(config, "sample_sigmas", None)
        if sample_sigmas:
            return len(sample_sigmas)
        return self.num_inference_steps

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        condition_images = [
            await context.image_to_pil(image) for image in self.images if image.is_set()
        ]
        size: dict[str, int] = {}
        if self.width > 0 and self.height > 0:
            # The VAE and patching need a 16 px grid.
            size = {"width": self.width // 16 * 16, "height": self.height // 16 * 16}

        output = await self.run_pipeline_in_thread(
            prompt=self.prompt,
            image=condition_images or None,
            negative_prompt=self.negative_prompt or None,
            true_cfg_scale=self.true_cfg_scale,
            num_inference_steps=self.num_inference_steps,
            output_resolution=self.output_resolution,
            generator=generator,
            callback_on_step_end=pipeline_progress_callback(
                self.id, self._step_count(), context
            ),
            callback_on_step_end_tensor_inputs=["latents"],
            **size,
        )
        image = output.images[0]
        run_gc("After Qwen-Image 2.1 inference", log_before_after=False)
        return await context.image_from_pil(image)


KREA_2_TURBO_REPO_ID = "krea/Krea-2-Turbo"
KREA_2_RAW_REPO_ID = "krea/Krea-2-Raw"


class Krea2(HuggingFacePipelineNode):
    """
    Generates images from text prompts using Krea 2.
    image, generation, AI, text-to-image, krea, photorealistic, turbo

    Use cases:
    - Generate photorealistic and aesthetic images in 8 steps with Krea 2 Turbo
    - Use Krea 2 Raw, the checkpoint before post-training, with guidance and negative prompts
    - Run a base model that many community LoRAs and finetunes target

    **Note:** Both repositories are gated: accept the Krea 2 Community License on
    Hugging Face and set HF_TOKEN before downloading.
    """

    model: HFTextToImage = Field(
        default=HFTextToImage(repo_id=KREA_2_TURBO_REPO_ID),
        description="The Krea 2 model to use for image generation.",
    )
    prompt: str = Field(
        default="A fox in the snow",
        description="Text description of the image to generate.",
    )
    negative_prompt: str = Field(
        default="",
        description="Describe what to avoid in the image. Only used when guidance_scale is above 0.",
    )
    width: int = Field(
        default=1024,
        description="Output image width in pixels. Should be a multiple of 16.",
        ge=256,
        le=2048,
    )
    height: int = Field(
        default=1024,
        description="Output image height in pixels. Should be a multiple of 16.",
        ge=256,
        le=2048,
    )
    num_inference_steps: int = Field(
        default=8,
        description="Denoising steps. 8 for Krea 2 Turbo, about 28 for Krea 2 Raw.",
        ge=1,
        le=100,
    )
    guidance_scale: float = Field(
        default=0.0,
        description="How strongly to follow the prompt. 0 for Krea 2 Turbo, about 4.5 for Krea 2 Raw.",
        ge=0.0,
        le=20.0,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Offload model components to CPU to reduce VRAM usage.",
    )

    _pipeline: Any = None

    @classmethod
    def get_recommended_models(cls) -> list[HuggingFaceModel]:
        return [
            HFTextToImage(
                repo_id=KREA_2_TURBO_REPO_ID,
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
            HFTextToImage(
                repo_id=KREA_2_RAW_REPO_ID,
                allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS,
            ),
        ]

    @classmethod
    def get_title(cls) -> str:
        return "Krea 2"

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return ["model", "prompt", "width", "height", "num_inference_steps"]

    def get_model_id(self) -> str:
        return self.model.repo_id or KREA_2_TURBO_REPO_ID

    async def preload_model(self, context: ProcessingContext):
        from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline

        if not await HF_FAST_CACHE.resolve(self.get_model_id(), "model_index.json"):
            raise ValueError(
                f"Model {self.get_model_id()} must be downloaded first from the recommended models"
            )

        self._pipeline = await self.load_model(
            context=context,
            model_class=Krea2Pipeline,
            model_id=self.get_model_id(),
            torch_dtype=available_torch_dtype(),
            device="cpu",
            local_files_only=True,
        )
        maybe_enable_cpu_offload(self._pipeline, self.enable_cpu_offload)

    async def move_to_device(self, device: str):
        # On MPS we skip offload and load fully onto the device, so move here.
        if self._pipeline is not None and (
            not self.enable_cpu_offload or is_mps_device()
        ):
            move_pipeline_to_device(self._pipeline, device)

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        generator = None
        if self.seed != -1:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)

        output = await self.run_pipeline_in_thread(
            prompt=self.prompt,
            negative_prompt=self.negative_prompt or None,
            height=self.height // 16 * 16,
            width=self.width // 16 * 16,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            generator=generator,
            callback_on_step_end=pipeline_progress_callback(
                self.id, self.num_inference_steps, context
            ),
            callback_on_step_end_tensor_inputs=["latents"],
        )
        image = output.images[0]
        run_gc("After Krea 2 inference", log_before_after=False)
        return await context.image_from_pil(image)


FLUX_3_KLEIN_REPO_ID = "black-forest-labs/flux-3-image-klein"
FLUX_3_KLEIN_BASE_REPO_ID = "black-forest-labs/flux-3-image-klein-base"
FLUX_3_KLEIN_PUP_REPO_ID = "black-forest-labs/flux-3-image-klein-pup"
FLUX_3_MAX_REFERENCES = 10
# The repos also carry the original single-file checkpoints at the root
# (`model.safetensors`, `ae.safetensors`) and FP8/NVFP4 copies under
# `variants/`. The Modular Diffusers loader reads only the component folders.
_FLUX_3_ALLOW_PATTERNS = [
    "text_encoder/*",
    "tokenizer/*",
    "transformer/*",
    "vae/*",
    "scheduler/*",
    "*.json",
]


def flux3_recommended_models() -> list[HuggingFaceModel]:
    return [
        HFTextToImage(
            repo_id=FLUX_3_KLEIN_REPO_ID, allow_patterns=_FLUX_3_ALLOW_PATTERNS
        ),
        HFTextToImage(
            repo_id=FLUX_3_KLEIN_BASE_REPO_ID, allow_patterns=_FLUX_3_ALLOW_PATTERNS
        ),
        # The optional 9B prompt upsampler, used when upsample_prompt is on.
        HFTextToImage(
            repo_id=FLUX_3_KLEIN_PUP_REPO_ID,
            allow_patterns=_DIFFUSERS_REPO_ALLOW_PATTERNS + ["**/*.jinja"],
        ),
    ]


def load_flux3_pipeline(
    modular_pipeline_class: Any,
    components_manager_class: Any,
    model_id: str,
    dtype: Any,
    upsample_prompt: bool,
    offload_device: str | None,
) -> Any:
    """Build the FLUX.3 modular pipeline, without the prompt upsampler unless asked.

    The upsampler is a 9B Qwen3.5 model that runs before every generation and
    adds about 28GB, so by default the step is removed from the blocks before
    the components load, which also keeps its weights from being fetched.
    """
    manager = components_manager_class() if offload_device else None
    pipeline = modular_pipeline_class.from_pretrained(
        model_id, components_manager=manager
    )
    if not upsample_prompt:
        blocks = pipeline.blocks
        if "prompt_upsampler" in blocks.sub_blocks:
            blocks.sub_blocks.pop("prompt_upsampler")
            pipeline = blocks.init_pipeline(model_id, components_manager=manager)
    # The model card loads the VAE in float32 and everything else in bfloat16.
    pipeline.load_components(dtype={"vae": torch.float32, "default": dtype})
    if manager is not None:
        manager.enable_auto_cpu_offload(device=offload_device)
    return pipeline


class Flux3Klein(HuggingFacePipelineNode):
    """
    Generates and edits images with Black Forest Labs' FLUX.3 Image Klein.
    image, generation, editing, AI, text-to-image, image-to-image, flux, flux3, klein, multi-reference

    Use cases:
    - Generate images from a prompt in 16 steps with the distilled checkpoint
    - Edit a photo with a text instruction by passing it as a reference image
    - Compose a scene from up to 10 reference images
    - Fine-tune or research with the undistilled Klein Base (50 steps, guidance)

    **Note:** FLUX Kommunity License: non-commercial use, and commercial use for
    organisations under US$5M annual revenue. The repositories are gated. Peak
    VRAM is about 31GB at 1024x1024 in bfloat16, so CPU offload is on by default.
    """

    model: HFTextToImage = Field(
        default=HFTextToImage(repo_id=FLUX_3_KLEIN_REPO_ID),
        description="The FLUX.3 Klein checkpoint. Klein is distilled (16 steps, no guidance); Klein Base is not.",
    )
    prompt: str = Field(
        default="A cat holding a sign that says hello world",
        description="Text description of the image, or the edit to apply to the reference images.",
    )
    images: list[ImageRef] = Field(
        default=[],
        description="Optional reference images (up to 10). Leave empty for text-to-image.",
    )
    width: int = Field(
        default=0,
        description="Output width in pixels. 0 uses the first reference image's width, or 1024 without references.",
        ge=0,
        le=2048,
    )
    height: int = Field(
        default=0,
        description="Output height in pixels. 0 uses the first reference image's height, or 1024 without references.",
        ge=0,
        le=2048,
    )
    num_inference_steps: int = Field(
        default=16,
        description="Denoising steps. 16 for Klein, 50 for Klein Base.",
        ge=1,
        le=100,
    )
    guidance_scale: float = Field(
        default=-1.0,
        description="Guidance for Klein Base (3.5 by default). -1 keeps the checkpoint's own setting; Klein ignores it.",
        ge=-1.0,
        le=20.0,
    )
    upsample_prompt: bool = Field(
        default=False,
        description=(
            "Expand the prompt with the 9B FLUX.3 prompt upsampler first, as the official pipeline does. "
            "Adds about 28GB and needs flux-3-image-klein-pup downloaded."
        ),
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducible generation. Use -1 for random.",
        ge=-1,
    )
    enable_cpu_offload: bool = Field(
        default=True,
        description="Move components on and off the GPU as the pipeline reaches them.",
    )

    _pipeline: Any = None

    @classmethod
    def get_recommended_models(cls) -> list[HuggingFaceModel]:
        return flux3_recommended_models()

    @classmethod
    def get_title(cls) -> str:
        return "FLUX.3 Klein"

    @classmethod
    def get_basic_fields(cls) -> list[str]:
        return ["model", "prompt", "images", "width", "height"]

    def get_model_id(self) -> str:
        return self.model.repo_id or FLUX_3_KLEIN_REPO_ID

    async def preload_model(self, context: ProcessingContext):
        import diffusers

        from nodetool.ml.core.model_manager import ModelManager

        model_id = self.get_model_id()
        if model_id == FLUX_3_KLEIN_PUP_REPO_ID:
            raise ValueError(
                "flux-3-image-klein-pup is the prompt upsampler, not an image model. "
                "Pick Klein or Klein Base and turn on upsample_prompt instead."
            )
        if not await HF_FAST_CACHE.resolve(model_id, "modular_model_index.json"):
            raise ValueError(
                f"Model {model_id} must be downloaded first from the recommended models"
            )

        device = context.device
        offload_device = (
            device if self.enable_cpu_offload and device.startswith("cuda") else None
        )
        cache_key = (
            f"{model_id}_Flux3Modular_upsample{self.upsample_prompt}"
            f"_offload{offload_device is not None}"
        )
        cached = ModelManager.get_model(cache_key)
        if cached is not None:
            self._pipeline = cached
            return

        self._pipeline = await asyncio.to_thread(
            load_flux3_pipeline,
            diffusers.ModularPipeline,
            diffusers.ComponentsManager,
            model_id,
            available_torch_dtype(),
            self.upsample_prompt,
            offload_device,
        )
        ModelManager.set_model(self.id, cache_key, self._pipeline)

    async def move_to_device(self, device: str):
        # With auto offload the components manager owns placement.
        if self._pipeline is None:
            return
        if self.enable_cpu_offload and device.startswith("cuda"):
            return
        move_pipeline_to_device(self._pipeline, device)

    def _apply_guidance(self) -> None:
        """Set the guider's scale for this run, or restore the checkpoint's own guider."""
        guider = getattr(self._pipeline, "guider", None)
        if guider is None:
            return
        default_guider = getattr(self._pipeline, "_nodetool_default_guider", None)
        if default_guider is None:
            default_guider = guider
            self._pipeline._nodetool_default_guider = default_guider
        if self.guidance_scale < 0:
            new_guider = default_guider
        else:
            new_guider = default_guider.new(guidance_scale=self.guidance_scale)
        self._pipeline.update_components(guider=new_guider)

    async def process(self, context: ProcessingContext) -> ImageRef:
        if self._pipeline is None:
            raise ValueError("Pipeline not initialized")

        references = [
            await context.image_to_pil(image) for image in self.images if image.is_set()
        ]
        if len(references) > FLUX_3_MAX_REFERENCES:
            raise ValueError(
                f"FLUX.3 Klein takes at most {FLUX_3_MAX_REFERENCES} reference images, "
                f"got {len(references)}."
            )

        generator = torch.Generator(device="cpu")
        if self.seed != -1:
            generator = generator.manual_seed(self.seed)

        kwargs: dict[str, Any] = {}
        if references:
            kwargs["image"] = [image.convert("RGB") for image in references]
        if self.width > 0 and self.height > 0:
            kwargs["width"] = self.width // 16 * 16
            kwargs["height"] = self.height // 16 * 16

        self._apply_guidance()
        images = await self.run_pipeline_in_thread(
            prompt=self.prompt,
            num_inference_steps=self.num_inference_steps,
            generator=generator,
            output="images",
            **kwargs,
        )
        run_gc("After FLUX.3 Klein inference", log_before_after=False)
        return await context.image_from_pil(images[0])
