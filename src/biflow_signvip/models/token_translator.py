"""
Multi-Condition Token Translator

Translates text input to discrete multi-condition tokens that can be
decoded by the FSQ Autoencoder. Maintains the original SignViP architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, Dict, List, Any
from dataclasses import dataclass
from einops import rearrange, repeat
import math


@dataclass
class TokenTranslatorConfig:
    """Configuration for Token Translator."""
    # Text encoder
    text_vocab_size: int = 32000
    text_embed_dim: int = 512
    max_text_length: int = 256
    
    # Target tokens
    target_vocab_size: int = 64000  # FSQ codebook size
    max_target_length: int = 256
    
    # Architecture
    hidden_dim: int = 512
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.1
    
    # Generation
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2
    
    # Training
    label_smoothing: float = 0.1


class TextEncoder(nn.Module):
    """Encode text input using transformer encoder."""
    
    def __init__(self, config: TokenTranslatorConfig):
        super().__init__()
        self.config = config
        
        # Token embedding
        self.token_embed = nn.Embedding(
            config.text_vocab_size,
            config.text_embed_dim,
            padding_idx=config.pad_token_id,
        )
        
        # Positional embedding
        self.pos_embed = nn.Parameter(
            torch.randn(1, config.max_text_length, config.text_embed_dim) * 0.02
        )
        
        # Project to hidden dim if different
        if config.text_embed_dim != config.hidden_dim:
            self.proj = nn.Linear(config.text_embed_dim, config.hidden_dim)
        else:
            self.proj = nn.Identity()
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=config.dropout,
            activation='gelu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_encoder_layers,
        )
        
        self.norm = nn.LayerNorm(config.hidden_dim)
    
    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            input_ids: Text token IDs of shape (B, S)
            attention_mask: Optional mask of shape (B, S)
        Returns:
            Encoded text of shape (B, S, hidden_dim)
            Key padding mask for decoder cross-attention
        """
        B, S = input_ids.shape
        
        # Embed tokens
        x = self.token_embed(input_ids)
        x = x + self.pos_embed[:, :S, :]
        x = self.proj(x)
        
        # Create padding mask
        if attention_mask is not None:
            # Transformer expects True for masked positions
            key_padding_mask = ~attention_mask.bool()
        else:
            key_padding_mask = None
        
        # Encode
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)
        x = self.norm(x)
        
        return x, key_padding_mask


class TokenDecoder(nn.Module):
    """Autoregressive decoder for generating multi-condition tokens."""
    
    def __init__(self, config: TokenTranslatorConfig):
        super().__init__()
        self.config = config
        
        # Token embedding
        self.token_embed = nn.Embedding(
            config.target_vocab_size + 3,  # +3 for BOS, EOS, PAD
            config.hidden_dim,
            padding_idx=config.pad_token_id,
        )
        
        # Positional embedding
        self.pos_embed = nn.Parameter(
            torch.randn(1, config.max_target_length, config.hidden_dim) * 0.02
        )
        
        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=config.dropout,
            activation='gelu',
            batch_first=True,
        )
        self.transformer = nn.TransformerDecoder(
            decoder_layer,
            num_layers=config.num_decoder_layers,
        )
        
        self.norm = nn.LayerNorm(config.hidden_dim)
        
        # Output projection
        self.output_proj = nn.Linear(config.hidden_dim, config.target_vocab_size + 3)
    
    def _generate_causal_mask(self, size: int, device: torch.device) -> Tensor:
        """Generate causal attention mask."""
        mask = torch.triu(torch.ones(size, size, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask
    
    def forward(
        self,
        target_ids: Tensor,
        encoder_output: Tensor,
        encoder_padding_mask: Optional[Tensor] = None,
        target_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            target_ids: Target token IDs of shape (B, T)
            encoder_output: Encoded text of shape (B, S, hidden_dim)
            encoder_padding_mask: Key padding mask for encoder output
            target_padding_mask: Padding mask for target
        Returns:
            Logits of shape (B, T, vocab_size)
        """
        B, T = target_ids.shape
        device = target_ids.device
        
        # Embed tokens
        x = self.token_embed(target_ids)
        x = x + self.pos_embed[:, :T, :]
        
        # Create masks
        tgt_mask = self._generate_causal_mask(T, device)
        
        if target_padding_mask is not None:
            tgt_key_padding_mask = ~target_padding_mask.bool()
        else:
            tgt_key_padding_mask = None
        
        # Decode
        x = self.transformer(
            x,
            encoder_output,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=encoder_padding_mask,
        )
        x = self.norm(x)
        
        # Project to vocabulary
        logits = self.output_proj(x)
        
        return logits


class TokenTranslator(nn.Module):
    """
    Complete Token Translator for text-to-discrete-token translation.
    
    Takes text input and generates discrete multi-condition tokens
    that can be decoded by the FSQ Autoencoder.
    """
    
    def __init__(self, config: Optional[TokenTranslatorConfig] = None):
        super().__init__()
        self.config = config or TokenTranslatorConfig()
        
        self.encoder = TextEncoder(self.config)
        self.decoder = TokenDecoder(self.config)
    
    def forward(
        self,
        input_ids: Tensor,
        target_ids: Tensor,
        input_attention_mask: Optional[Tensor] = None,
        target_attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Training forward pass.
        
        Args:
            input_ids: Text token IDs of shape (B, S)
            target_ids: Target multi-condition token IDs of shape (B, T)
            input_attention_mask: Mask for text input
            target_attention_mask: Mask for target
        Returns:
            Logits of shape (B, T, vocab_size)
        """
        # Encode text
        encoder_output, encoder_padding_mask = self.encoder(
            input_ids, input_attention_mask
        )
        
        # Decode to tokens
        logits = self.decoder(
            target_ids,
            encoder_output,
            encoder_padding_mask,
            target_attention_mask,
        )
        
        return logits
    
    def compute_loss(
        self,
        logits: Tensor,
        targets: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Compute cross-entropy loss with label smoothing.
        
        Args:
            logits: Predicted logits of shape (B, T, V)
            targets: Target token IDs of shape (B, T)
            mask: Optional mask for valid positions
        Returns:
            Loss tensor
            Dict of loss components
        """
        B, T, V = logits.shape
        
        # Flatten for loss computation
        logits_flat = rearrange(logits, 'b t v -> (b t) v')
        targets_flat = rearrange(targets, 'b t -> (b t)')
        
        # Cross-entropy with label smoothing
        loss = F.cross_entropy(
            logits_flat,
            targets_flat,
            ignore_index=self.config.pad_token_id,
            label_smoothing=self.config.label_smoothing,
        )
        
        # Compute accuracy
        with torch.no_grad():
            preds = logits_flat.argmax(dim=-1)
            valid_mask = targets_flat != self.config.pad_token_id
            accuracy = (preds == targets_flat)[valid_mask].float().mean()
        
        losses = {
            'ce_loss': loss,
            'accuracy': accuracy,
            'total': loss,
        }
        
        return loss, losses
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        input_attention_mask: Optional[Tensor] = None,
        max_length: Optional[int] = None,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        num_beams: int = 1,
    ) -> Tensor:
        """
        Generate multi-condition tokens from text.
        
        Args:
            input_ids: Text token IDs of shape (B, S)
            input_attention_mask: Attention mask for input
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            num_beams: Beam search width (1 = greedy/sampling)
        Returns:
            Generated token IDs of shape (B, T)
        """
        max_length = max_length or self.config.max_target_length
        B = input_ids.shape[0]
        device = input_ids.device
        
        # Encode text
        encoder_output, encoder_padding_mask = self.encoder(
            input_ids, input_attention_mask
        )
        
        if num_beams > 1:
            return self._beam_search(
                encoder_output,
                encoder_padding_mask,
                max_length,
                num_beams,
            )
        
        # Initialize with BOS token
        generated = torch.full(
            (B, 1),
            self.config.bos_token_id,
            dtype=torch.long,
            device=device,
        )
        
        # Autoregressive generation
        for _ in range(max_length - 1):
            # Get logits for next token
            logits = self.decoder(
                generated,
                encoder_output,
                encoder_padding_mask,
            )
            
            # Get last token logits
            next_logits = logits[:, -1, :] / temperature
            
            # Apply top-k filtering
            if top_k is not None:
                indices_to_remove = next_logits < torch.topk(next_logits, top_k)[0][..., -1, None]
                next_logits[indices_to_remove] = float('-inf')
            
            # Apply top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = False
                
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                next_logits[indices_to_remove] = float('-inf')
            
            # Sample or argmax
            if temperature > 0:
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            
            # Append to generated
            generated = torch.cat([generated, next_token], dim=1)
            
            # Check for EOS
            if (next_token == self.config.eos_token_id).all():
                break
        
        return generated
    
    def _beam_search(
        self,
        encoder_output: Tensor,
        encoder_padding_mask: Optional[Tensor],
        max_length: int,
        num_beams: int,
    ) -> Tensor:
        """Beam search decoding."""
        B = encoder_output.shape[0]
        device = encoder_output.device
        
        # Expand encoder outputs for beam search
        encoder_output = encoder_output.unsqueeze(1).expand(-1, num_beams, -1, -1)
        encoder_output = rearrange(encoder_output, 'b k s d -> (b k) s d')
        
        if encoder_padding_mask is not None:
            encoder_padding_mask = encoder_padding_mask.unsqueeze(1).expand(-1, num_beams, -1)
            encoder_padding_mask = rearrange(encoder_padding_mask, 'b k s -> (b k) s')
        
        # Initialize beams
        beam_scores = torch.zeros(B, num_beams, device=device)
        beam_scores[:, 1:] = float('-inf')  # Only first beam active initially
        beam_scores = rearrange(beam_scores, 'b k -> (b k)')
        
        # Initialize sequences
        generated = torch.full(
            (B * num_beams, 1),
            self.config.bos_token_id,
            dtype=torch.long,
            device=device,
        )
        
        # Track finished beams
        done = torch.zeros(B * num_beams, dtype=torch.bool, device=device)
        
        for step in range(max_length - 1):
            if done.all():
                break
            
            # Get logits
            logits = self.decoder(
                generated,
                encoder_output,
                encoder_padding_mask,
            )
            next_logits = F.log_softmax(logits[:, -1, :], dim=-1)
            
            # Add beam scores
            next_scores = next_logits + beam_scores.unsqueeze(-1)
            
            # Reshape for beam selection
            vocab_size = next_scores.shape[-1]
            next_scores = rearrange(next_scores, '(b k) v -> b (k v)', b=B, k=num_beams)
            
            # Select top beams
            top_scores, top_indices = torch.topk(next_scores, num_beams, dim=-1)
            
            # Get beam and token indices
            beam_indices = top_indices // vocab_size
            token_indices = top_indices % vocab_size
            
            # Update sequences
            batch_indices = torch.arange(B, device=device).unsqueeze(-1).expand(-1, num_beams)
            beam_indices_flat = batch_indices * num_beams + beam_indices
            beam_indices_flat = rearrange(beam_indices_flat, 'b k -> (b k)')
            
            generated = generated[beam_indices_flat]
            generated = torch.cat([
                generated,
                rearrange(token_indices, 'b k -> (b k) 1'),
            ], dim=1)
            
            beam_scores = rearrange(top_scores, 'b k -> (b k)')
            
            # Check for EOS
            done = done | (generated[:, -1] == self.config.eos_token_id)
        
        # Select best beam for each batch
        beam_scores = rearrange(beam_scores, '(b k) -> b k', b=B, k=num_beams)
        best_beams = beam_scores.argmax(dim=-1)
        
        generated = rearrange(generated, '(b k) t -> b k t', b=B, k=num_beams)
        best_sequences = generated[torch.arange(B, device=device), best_beams]
        
        return best_sequences


class PretrainedTextEncoder(nn.Module):
    """
    Wrapper for using pretrained text encoders (e.g., BERT, T5).
    """
    
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        hidden_dim: int = 512,
        freeze: bool = False,
    ):
        super().__init__()
        self.model_name = model_name
        self.hidden_dim = hidden_dim
        
        # Load pretrained model
        try:
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
        except ImportError:
            raise ImportError("transformers library required for pretrained encoders")
        
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
        
        # Project to hidden_dim
        model_hidden = self.model.config.hidden_size
        if model_hidden != hidden_dim:
            self.proj = nn.Linear(model_hidden, hidden_dim)
        else:
            self.proj = nn.Identity()
    
    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            input_ids: Token IDs of shape (B, S)
            attention_mask: Attention mask of shape (B, S)
        Returns:
            Encoded text of shape (B, S, hidden_dim)
            Key padding mask
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        
        hidden_states = outputs.last_hidden_state
        hidden_states = self.proj(hidden_states)
        
        # Create padding mask
        if attention_mask is not None:
            key_padding_mask = ~attention_mask.bool()
        else:
            key_padding_mask = None
        
        return hidden_states, key_padding_mask
    
    def tokenize(
        self,
        texts: List[str],
        max_length: int = 256,
    ) -> Dict[str, Tensor]:
        """Tokenize text input."""
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )


class TokenTranslatorWithPretrained(TokenTranslator):
    """Token Translator with pretrained text encoder."""
    
    def __init__(
        self,
        config: Optional[TokenTranslatorConfig] = None,
        pretrained_encoder: str = "bert-base-uncased",
        freeze_encoder: bool = False,
    ):
        # Skip parent __init__ to avoid creating duplicate encoder
        nn.Module.__init__(self)
        
        self.config = config or TokenTranslatorConfig()
        
        # Use pretrained encoder
        self.encoder = PretrainedTextEncoder(
            model_name=pretrained_encoder,
            hidden_dim=self.config.hidden_dim,
            freeze=freeze_encoder,
        )
        
        # Standard decoder
        self.decoder = TokenDecoder(self.config)
