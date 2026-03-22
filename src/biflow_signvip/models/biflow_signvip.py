"""
BiFlow-SignViP Complete Model

Integrates all components:
- Multi-Condition Encoder
- Bi-Flow ODE Generator
- FSQ Autoencoder
- Token Translator
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, Dict, List, Any
from dataclasses import dataclass, field
from pathlib import Path

from biflow_signvip.models.biflow_ode import BiFlowODE, BiFlowConfig
from biflow_signvip.models.multi_condition_encoder import (
    MultiConditionEncoder, MultiConditionConfig
)
from biflow_signvip.models.fsq_autoencoder import FSQAutoencoder, FSQConfig
from biflow_signvip.models.token_translator import TokenTranslator, TokenTranslatorConfig


@dataclass
class BiFlowSignViPConfig:
    """Complete configuration for BiFlow-SignViP model."""
    # Component configs
    biflow_config: BiFlowConfig = field(default_factory=BiFlowConfig)
    condition_config: MultiConditionConfig = field(default_factory=MultiConditionConfig)
    fsq_config: FSQConfig = field(default_factory=FSQConfig)
    translator_config: TokenTranslatorConfig = field(default_factory=TokenTranslatorConfig)
    
    # Model settings
    use_pretrained_text_encoder: bool = False
    pretrained_text_encoder: str = "bert-base-uncased"
    freeze_text_encoder: bool = False
    
    # Generation settings
    default_num_frames: int = 64
    default_ode_steps: int = 10
    default_solver: str = "euler"
    noise_perturbation: float = 0.1
    
    # Device settings
    device: str = "cuda"


class BiFlowSignViP(nn.Module):
    """
    Complete BiFlow-SignViP model for sign language video generation.
    
    Pipeline:
    1. Text → Token Translator → Discrete Tokens
    2. Discrete Tokens → FSQ Decoder → Continuous Embeddings
    3. Continuous Embeddings → Bi-Flow ODE → Video Frames
    """
    
    def __init__(self, config: Optional[BiFlowSignViPConfig] = None):
        super().__init__()
        self.config = config or BiFlowSignViPConfig()
        
        # Initialize components
        self.condition_encoder = MultiConditionEncoder(self.config.condition_config)
        self.biflow = BiFlowODE(self.config.biflow_config)
        self.fsq = FSQAutoencoder(self.config.fsq_config)
        
        # Token translator
        if self.config.use_pretrained_text_encoder:
            from biflow_signvip.models.token_translator import TokenTranslatorWithPretrained
            self.translator = TokenTranslatorWithPretrained(
                config=self.config.translator_config,
                pretrained_encoder=self.config.pretrained_text_encoder,
                freeze_encoder=self.config.freeze_text_encoder,
            )
        else:
            self.translator = TokenTranslator(self.config.translator_config)
        
        # Track component states
        self._stage1_trained = False
        self._stage2_trained = False
        self._stage3_trained = False
    
    def encode_conditions(
        self,
        body_keypoints: Tensor,
        left_hand: Tensor,
        right_hand: Tensor,
        face_keypoints: Tensor,
        mano_params: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Encode multi-modal conditions to embeddings.
        
        Args:
            body_keypoints: (B, T, 25, 3)
            left_hand: (B, T, 21, 3)
            right_hand: (B, T, 21, 3)
            face_keypoints: (B, T, 70, 3)
            mano_params: Optional MANO parameters
        
        Returns:
            Condition embeddings of shape (B, T, condition_dim)
        """
        return self.condition_encoder(
            body_keypoints=body_keypoints,
            left_hand=left_hand,
            right_hand=right_hand,
            face_keypoints=face_keypoints,
            mano_params=mano_params,
        )
    
    def conditions_to_tokens(self, conditions: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Convert condition embeddings to discrete tokens via FSQ.
        
        Args:
            conditions: Condition embeddings of shape (B, T, condition_dim)
        
        Returns:
            Quantized conditions of shape (B, T, fsq_dim)
            Token indices of shape (B, T)
        """
        return self.fsq.encode(conditions)
    
    def tokens_to_conditions(self, tokens: Tensor) -> Tensor:
        """
        Decode discrete tokens back to condition embeddings.
        
        Args:
            tokens: Token indices of shape (B, T)
        
        Returns:
            Condition embeddings of shape (B, T, condition_dim)
        """
        return self.fsq.decode_indices(tokens)
    
    def text_to_tokens(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        max_length: Optional[int] = None,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        num_beams: int = 1,
    ) -> Tensor:
        """
        Translate text to discrete condition tokens.
        
        Args:
            input_ids: Text token IDs of shape (B, S)
            attention_mask: Attention mask
            max_length: Maximum output length
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Nucleus sampling
            num_beams: Beam search width
        
        Returns:
            Generated token IDs of shape (B, T)
        """
        return self.translator.generate(
            input_ids=input_ids,
            input_attention_mask=attention_mask,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            num_beams=num_beams,
        )
    
    def generate_from_conditions(
        self,
        conditions: Tensor,
        initial_frame: Tensor,
        num_frames: Optional[int] = None,
        num_steps: Optional[int] = None,
        solver: Optional[str] = None,
        noise_perturbation: Optional[float] = None,
    ) -> Tensor:
        """
        Generate video frames from condition embeddings.
        
        Args:
            conditions: Condition embeddings of shape (B, S, condition_dim)
            initial_frame: Starting frame of shape (B, C, H, W)
            num_frames: Number of frames to generate
            num_steps: ODE solver steps
            solver: ODE solver type
            noise_perturbation: Noise added to initial state
        
        Returns:
            Generated frames of shape (B, T, C, H, W)
        """
        num_frames = num_frames or self.config.default_num_frames
        num_steps = num_steps or self.config.default_ode_steps
        solver = solver or self.config.default_solver
        noise_perturbation = noise_perturbation if noise_perturbation is not None else self.config.noise_perturbation
        
        return self.biflow.generate(
            initial_frame=initial_frame,
            condition=conditions,
            num_frames=num_frames,
            num_steps=num_steps,
            solver=solver,
            noise_perturbation=noise_perturbation,
        )
    
    def generate_from_tokens(
        self,
        tokens: Tensor,
        initial_frame: Tensor,
        num_frames: Optional[int] = None,
        num_steps: Optional[int] = None,
        solver: Optional[str] = None,
    ) -> Tensor:
        """
        Generate video frames from discrete tokens.
        
        Args:
            tokens: Token indices of shape (B, T)
            initial_frame: Starting frame of shape (B, C, H, W)
            num_frames: Number of frames to generate
            num_steps: ODE solver steps
            solver: ODE solver type
        
        Returns:
            Generated frames of shape (B, num_frames, C, H, W)
        """
        # Decode tokens to conditions
        conditions = self.tokens_to_conditions(tokens)
        
        # Generate video
        return self.generate_from_conditions(
            conditions=conditions,
            initial_frame=initial_frame,
            num_frames=num_frames,
            num_steps=num_steps,
            solver=solver,
        )
    
    def generate_from_text(
        self,
        input_ids: Tensor,
        initial_frame: Tensor,
        attention_mask: Optional[Tensor] = None,
        num_frames: Optional[int] = None,
        num_steps: Optional[int] = None,
        solver: Optional[str] = None,
        translation_kwargs: Optional[Dict] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Full pipeline: text to video.
        
        Args:
            input_ids: Text token IDs of shape (B, S)
            initial_frame: Starting frame of shape (B, C, H, W)
            attention_mask: Attention mask for text
            num_frames: Number of frames to generate
            num_steps: ODE solver steps
            solver: ODE solver type
            translation_kwargs: Additional kwargs for translation
        
        Returns:
            Generated frames of shape (B, num_frames, C, H, W)
            Generated tokens of shape (B, T)
        """
        translation_kwargs = translation_kwargs or {}
        
        # Text to tokens
        tokens = self.text_to_tokens(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **translation_kwargs,
        )
        
        # Tokens to video
        frames = self.generate_from_tokens(
            tokens=tokens,
            initial_frame=initial_frame,
            num_frames=num_frames,
            num_steps=num_steps,
            solver=solver,
        )
        
        return frames, tokens
    
    def forward_stage1(
        self,
        frames: Tensor,
        body_keypoints: Tensor,
        left_hand: Tensor,
        right_hand: Tensor,
        face_keypoints: Tensor,
        noise_level: Optional[float] = None,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Stage 1 forward: Train bi-flow generator with condition encoder.
        
        Args:
            frames: Video frames of shape (B, T, C, H, W)
            body_keypoints, left_hand, right_hand, face_keypoints: Pose data
            noise_level: Noise injection level
        
        Returns:
            Reconstructed frames
            Loss components dict
        """
        # Encode conditions
        conditions = self.encode_conditions(
            body_keypoints=body_keypoints,
            left_hand=left_hand,
            right_hand=right_hand,
            face_keypoints=face_keypoints,
        )
        
        # Bi-flow forward
        output_frames, components = self.biflow(
            frames=frames,
            condition=conditions,
            noise_level=noise_level,
            return_loss_components=True,
        )
        
        return output_frames, components
    
    def forward_stage2(
        self,
        conditions: Tensor,
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """
        Stage 2 forward: Train FSQ autoencoder.
        
        Args:
            conditions: Condition embeddings of shape (B, T, condition_dim)
        
        Returns:
            Reconstructed conditions
            Token indices
            Loss components dict
        """
        # FSQ forward
        recon_conditions, indices = self.fsq(conditions, return_indices=True)
        
        # Compute loss
        _, losses = self.fsq.compute_loss(conditions, recon_conditions)
        
        return recon_conditions, indices, losses
    
    def forward_stage3(
        self,
        input_ids: Tensor,
        target_ids: Tensor,
        input_attention_mask: Optional[Tensor] = None,
        target_attention_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Stage 3 forward: Train token translator.
        
        Args:
            input_ids: Text token IDs
            target_ids: Target condition token IDs
            input_attention_mask: Text attention mask
            target_attention_mask: Target attention mask
        
        Returns:
            Logits
            Loss components dict
        """
        # Translator forward
        logits = self.translator(
            input_ids=input_ids,
            target_ids=target_ids,
            input_attention_mask=input_attention_mask,
            target_attention_mask=target_attention_mask,
        )
        
        # Compute loss
        _, losses = self.translator.compute_loss(
            logits=logits,
            targets=target_ids[:, 1:],  # Shift for teacher forcing
            mask=target_attention_mask[:, 1:] if target_attention_mask is not None else None,
        )
        
        return logits, losses
    
    def freeze_stage1(self):
        """Freeze Stage 1 components (condition encoder + bi-flow)."""
        for param in self.condition_encoder.parameters():
            param.requires_grad = False
        for param in self.biflow.parameters():
            param.requires_grad = False
        self._stage1_trained = True
    
    def freeze_stage2(self):
        """Freeze Stage 2 components (FSQ autoencoder)."""
        for param in self.fsq.parameters():
            param.requires_grad = False
        self._stage2_trained = True
    
    def freeze_stage3(self):
        """Freeze Stage 3 components (token translator)."""
        for param in self.translator.parameters():
            param.requires_grad = False
        self._stage3_trained = True
    
    def unfreeze_all(self):
        """Unfreeze all components."""
        for param in self.parameters():
            param.requires_grad = True
    
    def save_checkpoint(
        self,
        path: str,
        stage: Optional[int] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        epoch: int = 0,
        **kwargs,
    ):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'config': self.config,
            'stage1_trained': self._stage1_trained,
            'stage2_trained': self._stage2_trained,
            'stage3_trained': self._stage3_trained,
            'epoch': epoch,
            **kwargs,
        }
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        
        torch.save(checkpoint, path)
    
    @classmethod
    def load_checkpoint(
        cls,
        path: str,
        map_location: str = 'cpu',
    ) -> Tuple['BiFlowSignViP', Dict]:
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=map_location)
        
        config = checkpoint.get('config', BiFlowSignViPConfig())
        model = cls(config)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        model._stage1_trained = checkpoint.get('stage1_trained', False)
        model._stage2_trained = checkpoint.get('stage2_trained', False)
        model._stage3_trained = checkpoint.get('stage3_trained', False)
        
        return model, checkpoint
    
    def get_num_params(self, trainable_only: bool = False) -> Dict[str, int]:
        """Get parameter counts for each component."""
        def count_params(module: nn.Module) -> int:
            if trainable_only:
                return sum(p.numel() for p in module.parameters() if p.requires_grad)
            return sum(p.numel() for p in module.parameters())
        
        return {
            'condition_encoder': count_params(self.condition_encoder),
            'biflow': count_params(self.biflow),
            'fsq': count_params(self.fsq),
            'translator': count_params(self.translator),
            'total': count_params(self),
        }


class BiFlowSignViPInference:
    """
    Inference wrapper for BiFlow-SignViP with optimizations.
    """
    
    def __init__(
        self,
        model: BiFlowSignViP,
        device: str = 'cuda',
        use_amp: bool = True,
    ):
        self.model = model.to(device).eval()
        self.device = device
        self.use_amp = use_amp
        
        # Compile model for faster inference (PyTorch 2.0+)
        try:
            self.model = torch.compile(self.model, mode='reduce-overhead')
        except Exception:
            pass  # Compilation not available
    
    @torch.no_grad()
    def generate(
        self,
        text: str,
        initial_frame: Tensor,
        tokenizer: Any,
        num_frames: int = 64,
        num_steps: int = 10,
        solver: str = 'euler',
        temperature: float = 1.0,
    ) -> Tensor:
        """
        Generate sign language video from text.
        
        Args:
            text: Input text
            initial_frame: Starting frame of shape (C, H, W) or (1, C, H, W)
            tokenizer: Text tokenizer
            num_frames: Number of frames to generate
            num_steps: ODE solver steps
            solver: ODE solver type
            temperature: Sampling temperature for translation
        
        Returns:
            Generated video frames of shape (1, T, C, H, W)
        """
        # Tokenize text
        tokens = tokenizer(
            text,
            return_tensors='pt',
            padding=True,
            truncation=True,
        )
        input_ids = tokens['input_ids'].to(self.device)
        attention_mask = tokens.get('attention_mask', None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        
        # Prepare initial frame
        if initial_frame.dim() == 3:
            initial_frame = initial_frame.unsqueeze(0)
        initial_frame = initial_frame.to(self.device)
        
        # Generate with AMP
        with torch.cuda.amp.autocast(enabled=self.use_amp):
            frames, tokens = self.model.generate_from_text(
                input_ids=input_ids,
                initial_frame=initial_frame,
                attention_mask=attention_mask,
                num_frames=num_frames,
                num_steps=num_steps,
                solver=solver,
                translation_kwargs={'temperature': temperature},
            )
        
        return frames
