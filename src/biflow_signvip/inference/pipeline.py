"""
Inference Pipeline

Optimized inference pipeline for sign language video generation
with support for multiple ODE solvers and batched generation.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Dict, Any, List, Union
from dataclasses import dataclass
import time
from pathlib import Path


@dataclass
class InferenceConfig:
    """Configuration for inference pipeline."""
    # Generation settings
    num_frames: int = 64
    num_ode_steps: int = 10
    solver_type: str = "euler"  # euler, heun, rk4, dopri5
    noise_perturbation: float = 0.1
    
    # Translation settings
    temperature: float = 1.0
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    num_beams: int = 1
    max_text_length: int = 256
    
    # Optimization
    use_amp: bool = True
    use_compile: bool = True
    batch_size: int = 1
    
    # Output
    output_format: str = "mp4"
    fps: int = 25
    
    # Device
    device: str = "cuda"


class BiFlowInference:
    """
    Optimized inference pipeline for BiFlow-SignViP.
    
    Supports:
    - Multiple ODE solvers (Euler, Heun, RK4, adaptive)
    - Mixed precision inference
    - Torch compilation for speedup
    - Batched generation
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Optional[InferenceConfig] = None,
        tokenizer: Optional[Any] = None,
    ):
        self.config = config or InferenceConfig()
        self.device = torch.device(self.config.device)
        self.tokenizer = tokenizer
        
        # Move model to device
        self.model = model.to(self.device).eval()
        
        # Compile model for faster inference
        if self.config.use_compile:
            try:
                self.model = torch.compile(self.model, mode='reduce-overhead')
            except Exception as e:
                print(f"Model compilation failed: {e}")
        
        # Setup AMP
        self.amp_dtype = torch.float16 if self.config.use_amp else torch.float32
        
        # Tracking
        self._last_inference_time = 0
        self._last_nfe = 0
    
    @torch.no_grad()
    def generate_from_text(
        self,
        text: Union[str, List[str]],
        initial_frame: Optional[Tensor] = None,
        num_frames: Optional[int] = None,
        num_steps: Optional[int] = None,
        solver: Optional[str] = None,
        return_tokens: bool = False,
    ) -> Union[Tensor, tuple]:
        """
        Generate sign language video from text input.
        
        Args:
            text: Input text or list of texts
            initial_frame: Starting frame (optional, will use noise if not provided)
            num_frames: Number of frames to generate
            num_steps: ODE solver steps
            solver: ODE solver type
            return_tokens: Whether to also return intermediate tokens
        
        Returns:
            Generated video tensor of shape (B, T, C, H, W)
            Optionally: tuple of (video, tokens)
        """
        start_time = time.perf_counter()
        
        # Handle single text input
        if isinstance(text, str):
            text = [text]
        
        batch_size = len(text)
        num_frames = num_frames or self.config.num_frames
        num_steps = num_steps or self.config.num_ode_steps
        solver = solver or self.config.solver_type
        
        # Tokenize text
        if self.tokenizer is not None:
            tokens = self.tokenizer(
                text,
                padding=True,
                truncation=True,
                max_length=self.config.max_text_length,
                return_tensors='pt',
            )
            input_ids = tokens['input_ids'].to(self.device)
            attention_mask = tokens.get('attention_mask')
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
        else:
            raise ValueError("Tokenizer required for text-to-video generation")
        
        # Get or create initial frame
        if initial_frame is None:
            initial_frame = self._create_initial_frame(batch_size)
        else:
            initial_frame = initial_frame.to(self.device)
            if initial_frame.dim() == 3:
                initial_frame = initial_frame.unsqueeze(0)
        
        # Generate with AMP
        with torch.cuda.amp.autocast(enabled=self.config.use_amp, dtype=self.amp_dtype):
            # Get model's generation method
            if hasattr(self.model, 'generate_from_text'):
                video, gen_tokens = self.model.generate_from_text(
                    input_ids=input_ids,
                    initial_frame=initial_frame,
                    attention_mask=attention_mask,
                    num_frames=num_frames,
                    num_steps=num_steps,
                    solver=solver,
                    translation_kwargs={
                        'temperature': self.config.temperature,
                        'top_k': self.config.top_k,
                        'top_p': self.config.top_p,
                        'num_beams': self.config.num_beams,
                    },
                )
            else:
                # Fallback: step-by-step generation
                video, gen_tokens = self._generate_stepwise(
                    input_ids, attention_mask, initial_frame,
                    num_frames, num_steps, solver
                )
        
        # Track metrics
        self._last_inference_time = time.perf_counter() - start_time
        self._last_nfe = getattr(self.model, 'last_nfe', num_steps * num_frames)
        
        if return_tokens:
            return video, gen_tokens
        return video
    
    @torch.no_grad()
    def generate_from_conditions(
        self,
        conditions: Tensor,
        initial_frame: Optional[Tensor] = None,
        num_frames: Optional[int] = None,
        num_steps: Optional[int] = None,
        solver: Optional[str] = None,
    ) -> Tensor:
        """
        Generate video from condition embeddings directly.
        
        Args:
            conditions: Condition embeddings (B, S, D)
            initial_frame: Starting frame
            num_frames: Number of frames to generate
            num_steps: ODE solver steps
            solver: ODE solver type
        
        Returns:
            Generated video tensor
        """
        start_time = time.perf_counter()
        
        conditions = conditions.to(self.device)
        num_frames = num_frames or self.config.num_frames
        num_steps = num_steps or self.config.num_ode_steps
        solver = solver or self.config.solver_type
        
        batch_size = conditions.shape[0]
        
        if initial_frame is None:
            initial_frame = self._create_initial_frame(batch_size)
        else:
            initial_frame = initial_frame.to(self.device)
        
        with torch.cuda.amp.autocast(enabled=self.config.use_amp, dtype=self.amp_dtype):
            video = self.model.generate_from_conditions(
                conditions=conditions,
                initial_frame=initial_frame,
                num_frames=num_frames,
                num_steps=num_steps,
                solver=solver,
            )
        
        self._last_inference_time = time.perf_counter() - start_time
        
        return video
    
    def _create_initial_frame(self, batch_size: int) -> Tensor:
        """Create initial frame with small noise."""
        # Get frame dimensions from model config
        if hasattr(self.model, 'config'):
            H = getattr(self.model.config, 'frame_height', 256)
            W = getattr(self.model.config, 'frame_width', 256)
            C = getattr(self.model.config, 'frame_channels', 3)
        else:
            H, W, C = 256, 256, 3
        
        # Create frame with small noise
        frame = torch.randn(batch_size, C, H, W, device=self.device)
        frame = frame * self.config.noise_perturbation
        
        return frame
    
    def _generate_stepwise(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor],
        initial_frame: Tensor,
        num_frames: int,
        num_steps: int,
        solver: str,
    ) -> tuple:
        """Fallback stepwise generation."""
        # Translate text to tokens
        tokens = self.model.text_to_tokens(
            input_ids=input_ids,
            attention_mask=attention_mask,
            temperature=self.config.temperature,
        )
        
        # Decode tokens to conditions
        conditions = self.model.tokens_to_conditions(tokens)
        
        # Generate video
        video = self.model.generate_from_conditions(
            conditions=conditions,
            initial_frame=initial_frame,
            num_frames=num_frames,
            num_steps=num_steps,
            solver=solver,
        )
        
        return video, tokens
    
    def save_video(
        self,
        video: Tensor,
        output_path: str,
        fps: Optional[int] = None,
    ) -> str:
        """
        Save generated video to file.
        
        Args:
            video: Video tensor (B, T, C, H, W) or (T, C, H, W)
            output_path: Output file path
            fps: Frames per second
        
        Returns:
            Path to saved video
        """
        import cv2
        
        fps = fps or self.config.fps
        
        # Handle batch dimension
        if video.dim() == 5:
            video = video[0]
        
        # Convert to numpy (T, H, W, C)
        video = video.cpu().numpy()
        if video.shape[1] == 3:  # (T, C, H, W)
            video = video.transpose(0, 2, 3, 1)
        
        # Denormalize
        video = ((video + 1) * 127.5).clip(0, 255).astype('uint8')
        
        # Write video
        T, H, W, C = video.shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
        
        for t in range(T):
            frame = cv2.cvtColor(video[t], cv2.COLOR_RGB2BGR)
            out.write(frame)
        
        out.release()
        return output_path
    
    def get_inference_stats(self) -> Dict[str, float]:
        """Get statistics from last inference."""
        return {
            'inference_time': self._last_inference_time,
            'nfe': self._last_nfe,
            'fps': self.config.num_frames / self._last_inference_time if self._last_inference_time > 0 else 0,
        }
    
    def benchmark(
        self,
        num_runs: int = 10,
        warmup_runs: int = 3,
        text: str = "Hello, how are you?",
    ) -> Dict[str, float]:
        """
        Benchmark inference performance.
        
        Args:
            num_runs: Number of timed runs
            warmup_runs: Number of warmup runs
            text: Test text for generation
        
        Returns:
            Dict with timing statistics
        """
        times = []
        
        # Warmup
        for _ in range(warmup_runs):
            _ = self.generate_from_text(text)
            torch.cuda.synchronize()
        
        # Timed runs
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            
            _ = self.generate_from_text(text)
            
            torch.cuda.synchronize()
            end = time.perf_counter()
            
            times.append(end - start)
        
        times = torch.tensor(times)
        
        return {
            'mean_time': times.mean().item(),
            'std_time': times.std().item(),
            'min_time': times.min().item(),
            'max_time': times.max().item(),
            'fps': self.config.num_frames / times.mean().item(),
        }


class BatchedInference:
    """Batched inference for processing multiple inputs efficiently."""
    
    def __init__(
        self,
        pipeline: BiFlowInference,
        batch_size: int = 4,
    ):
        self.pipeline = pipeline
        self.batch_size = batch_size
    
    @torch.no_grad()
    def generate_batch(
        self,
        texts: List[str],
        progress_callback: Optional[callable] = None,
    ) -> List[Tensor]:
        """
        Generate videos for multiple texts.
        
        Args:
            texts: List of input texts
            progress_callback: Optional callback for progress updates
        
        Returns:
            List of generated video tensors
        """
        results = []
        
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            
            videos = self.pipeline.generate_from_text(batch_texts)
            
            # Split batch into individual videos
            for j in range(videos.shape[0]):
                results.append(videos[j])
            
            if progress_callback:
                progress_callback(min(i + self.batch_size, len(texts)), len(texts))
        
        return results
