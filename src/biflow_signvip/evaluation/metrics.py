"""
Comprehensive Evaluation Metrics

Implements all metrics for sign language video generation evaluation:
- Semantic Fidelity: BLEU, ROUGE, METEOR
- Video Quality: FVD, FID, LPIPS, PSNR, SSIM
- Temporal Coherence: Optical flow, pose consistency, hand smoothness
- Efficiency: FPS, NFE, memory, FLOPs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass
import numpy as np
import time
from collections import defaultdict

try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False

try:
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    from torchmetrics import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio
    TORCHMETRICS_AVAILABLE = True
except ImportError:
    TORCHMETRICS_AVAILABLE = False


@dataclass
class MetricResult:
    """Container for metric results."""
    name: str
    value: float
    std: Optional[float] = None
    samples: Optional[List[float]] = None
    metadata: Optional[Dict[str, Any]] = None


class SemanticMetrics:
    """
    Semantic Fidelity Metrics
    
    Measures how well generated videos preserve semantic meaning:
    - Video-to-text back-translation (BLEU, ROUGE, METEOR)
    - Pose-to-text back-translation
    """
    
    def __init__(
        self,
        sign_recognition_model: Optional[nn.Module] = None,
        device: str = 'cuda',
    ):
        self.device = device
        self.sign_recognition_model = sign_recognition_model
        
        # Initialize NLP metrics
        try:
            import nltk
            nltk.download('punkt', quiet=True)
            nltk.download('wordnet', quiet=True)
            self._nltk_available = True
        except ImportError:
            self._nltk_available = False
        
        try:
            from rouge_score import rouge_scorer
            self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
            self._rouge_available = True
        except ImportError:
            self._rouge_available = False
    
    def compute_bleu(
        self,
        predictions: List[str],
        references: List[str],
        max_n: int = 4,
    ) -> Dict[str, float]:
        """
        Compute BLEU-1 through BLEU-n scores.
        
        Args:
            predictions: List of predicted texts
            references: List of reference texts
            max_n: Maximum n-gram to compute
        
        Returns:
            Dict with BLEU-1 through BLEU-n scores
        """
        try:
            from sacrebleu import corpus_bleu
            import nltk
        except ImportError:
            return {f'bleu_{i}': 0.0 for i in range(1, max_n + 1)}
        
        results = {}
        
        for n in range(1, max_n + 1):
            # Compute BLEU-n
            weights = tuple([1.0/n] * n + [0.0] * (4-n))
            
            # Use NLTK for individual BLEU scores
            scores = []
            for pred, ref in zip(predictions, references):
                pred_tokens = nltk.word_tokenize(pred.lower())
                ref_tokens = nltk.word_tokenize(ref.lower())
                
                try:
                    score = nltk.translate.bleu_score.sentence_bleu(
                        [ref_tokens],
                        pred_tokens,
                        weights=weights[:n],
                    )
                except ZeroDivisionError:
                    score = 0.0
                
                scores.append(score)
            
            results[f'bleu_{n}'] = np.mean(scores)
        
        return results
    
    def compute_rouge_l(
        self,
        predictions: List[str],
        references: List[str],
    ) -> float:
        """Compute ROUGE-L score."""
        if not self._rouge_available:
            return 0.0
        
        scores = []
        for pred, ref in zip(predictions, references):
            result = self.rouge_scorer.score(ref, pred)
            scores.append(result['rougeL'].fmeasure)
        
        return np.mean(scores)
    
    def compute_meteor(
        self,
        predictions: List[str],
        references: List[str],
    ) -> float:
        """Compute METEOR score."""
        if not self._nltk_available:
            return 0.0
        
        try:
            import nltk
            scores = []
            for pred, ref in zip(predictions, references):
                pred_tokens = nltk.word_tokenize(pred.lower())
                ref_tokens = nltk.word_tokenize(ref.lower())
                score = nltk.translate.meteor_score.meteor_score([ref_tokens], pred_tokens)
                scores.append(score)
            return np.mean(scores)
        except Exception:
            return 0.0
    
    @torch.no_grad()
    def video_to_text(
        self,
        videos: Tensor,
    ) -> List[str]:
        """
        Back-translate videos to text using sign recognition model.
        
        Args:
            videos: Video tensor of shape (B, T, C, H, W)
        
        Returns:
            List of predicted text strings
        """
        if self.sign_recognition_model is None:
            return [""] * videos.shape[0]
        
        self.sign_recognition_model.eval()
        videos = videos.to(self.device)
        
        # This would use the actual sign recognition model
        # Placeholder for demonstration
        predictions = self.sign_recognition_model(videos)
        
        return predictions
    
    def compute_all(
        self,
        generated_videos: Tensor,
        ground_truth_texts: List[str],
    ) -> Dict[str, float]:
        """
        Compute all semantic metrics.
        
        Args:
            generated_videos: Generated video tensor
            ground_truth_texts: Ground truth text strings
        
        Returns:
            Dict of all semantic metrics
        """
        # Back-translate videos
        predicted_texts = self.video_to_text(generated_videos)
        
        results = {}
        
        # BLEU scores
        bleu_scores = self.compute_bleu(predicted_texts, ground_truth_texts)
        results.update(bleu_scores)
        
        # ROUGE-L
        results['rouge_l'] = self.compute_rouge_l(predicted_texts, ground_truth_texts)
        
        # METEOR
        results['meteor'] = self.compute_meteor(predicted_texts, ground_truth_texts)
        
        return results


class VideoQualityMetrics:
    """
    Video Quality Metrics
    
    Measures visual quality of generated videos:
    - FVD: Fréchet Video Distance
    - FID: Fréchet Inception Distance (per frame)
    - LPIPS: Learned Perceptual Image Patch Similarity
    - PSNR: Peak Signal-to-Noise Ratio
    - SSIM: Structural Similarity Index
    """
    
    def __init__(
        self,
        device: str = 'cuda',
        fid_feature_dim: int = 2048,
    ):
        self.device = device
        
        # Initialize metrics
        if TORCHMETRICS_AVAILABLE:
            self.fid = FrechetInceptionDistance(feature=fid_feature_dim).to(device)
            self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
            self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
        
        if LPIPS_AVAILABLE:
            self.lpips_model = lpips.LPIPS(net='vgg').to(device)
        
        # I3D model for FVD (placeholder)
        self.i3d_model = None
    
    def _load_i3d(self):
        """Load I3D model for FVD computation."""
        if self.i3d_model is not None:
            return
        
        # Placeholder - would load actual I3D model
        # from torchvision.models.video import r3d_18
        # self.i3d_model = r3d_18(pretrained=True)
        pass
    
    @torch.no_grad()
    def compute_fvd(
        self,
        real_videos: Tensor,
        generated_videos: Tensor,
    ) -> float:
        """
        Compute Fréchet Video Distance using I3D features.
        
        Args:
            real_videos: Real videos (B, T, C, H, W)
            generated_videos: Generated videos (B, T, C, H, W)
        
        Returns:
            FVD score (lower is better)
        """
        self._load_i3d()
        
        if self.i3d_model is None:
            # Fallback: compute FID on sampled frames
            return self._compute_fvd_fallback(real_videos, generated_videos)
        
        # Extract I3D features
        real_features = self._extract_i3d_features(real_videos)
        gen_features = self._extract_i3d_features(generated_videos)
        
        # Compute Fréchet distance
        return self._frechet_distance(real_features, gen_features)
    
    def _compute_fvd_fallback(
        self,
        real_videos: Tensor,
        generated_videos: Tensor,
    ) -> float:
        """Fallback FVD using frame-level FID."""
        # Sample frames
        T = real_videos.shape[1]
        sample_idx = torch.linspace(0, T-1, min(T, 16)).long()
        
        real_frames = real_videos[:, sample_idx].flatten(0, 1)
        gen_frames = generated_videos[:, sample_idx].flatten(0, 1)
        
        return self.compute_fid(real_frames, gen_frames)
    
    def _extract_i3d_features(self, videos: Tensor) -> Tensor:
        """Extract I3D features from videos."""
        videos = videos.to(self.device)
        # Reshape for I3D: (B, C, T, H, W)
        videos = videos.permute(0, 2, 1, 3, 4)
        
        if self.i3d_model is not None:
            features = self.i3d_model(videos)
        else:
            features = videos.flatten(1)
        
        return features
    
    def _frechet_distance(
        self,
        features1: Tensor,
        features2: Tensor,
    ) -> float:
        """Compute Fréchet distance between two feature distributions."""
        mu1 = features1.mean(dim=0)
        mu2 = features2.mean(dim=0)
        
        sigma1 = torch.cov(features1.T)
        sigma2 = torch.cov(features2.T)
        
        # Fréchet distance
        diff = mu1 - mu2
        
        # Matrix square root using eigendecomposition
        covmean = self._matrix_sqrt(sigma1 @ sigma2)
        
        fid = (diff @ diff + torch.trace(sigma1) + torch.trace(sigma2) - 
               2 * torch.trace(covmean))
        
        return fid.item()
    
    def _matrix_sqrt(self, matrix: Tensor) -> Tensor:
        """Compute matrix square root."""
        eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
        eigenvalues = torch.clamp(eigenvalues, min=0)
        sqrt_eigenvalues = torch.sqrt(eigenvalues)
        return eigenvectors @ torch.diag(sqrt_eigenvalues) @ eigenvectors.T
    
    @torch.no_grad()
    def compute_fid(
        self,
        real_images: Tensor,
        generated_images: Tensor,
    ) -> float:
        """
        Compute Fréchet Inception Distance for frames.
        
        Args:
            real_images: Real images (B, C, H, W)
            generated_images: Generated images (B, C, H, W)
        
        Returns:
            FID score
        """
        if not TORCHMETRICS_AVAILABLE:
            return 0.0
        
        # Normalize to [0, 255] uint8 for torchmetrics
        real_images = ((real_images + 1) * 127.5).clamp(0, 255).to(torch.uint8)
        generated_images = ((generated_images + 1) * 127.5).clamp(0, 255).to(torch.uint8)
        
        self.fid.reset()
        self.fid.update(real_images.to(self.device), real=True)
        self.fid.update(generated_images.to(self.device), real=False)
        
        return self.fid.compute().item()
    
    @torch.no_grad()
    def compute_lpips(
        self,
        images1: Tensor,
        images2: Tensor,
    ) -> float:
        """
        Compute LPIPS perceptual similarity.
        
        Args:
            images1: First set of images (B, C, H, W)
            images2: Second set of images (B, C, H, W)
        
        Returns:
            Mean LPIPS score (lower is better, more similar)
        """
        if not LPIPS_AVAILABLE:
            return 0.0
        
        images1 = images1.to(self.device)
        images2 = images2.to(self.device)
        
        scores = self.lpips_model(images1, images2)
        return scores.mean().item()
    
    @torch.no_grad()
    def compute_psnr(
        self,
        predictions: Tensor,
        targets: Tensor,
    ) -> float:
        """Compute Peak Signal-to-Noise Ratio."""
        if not TORCHMETRICS_AVAILABLE:
            # Manual computation
            mse = F.mse_loss(predictions, targets)
            if mse == 0:
                return float('inf')
            return (10 * torch.log10(1.0 / mse)).item()
        
        self.psnr.reset()
        return self.psnr(predictions.to(self.device), targets.to(self.device)).item()
    
    @torch.no_grad()
    def compute_ssim(
        self,
        predictions: Tensor,
        targets: Tensor,
    ) -> float:
        """Compute Structural Similarity Index."""
        if not TORCHMETRICS_AVAILABLE:
            return 0.0
        
        self.ssim.reset()
        return self.ssim(predictions.to(self.device), targets.to(self.device)).item()
    
    def compute_all(
        self,
        real_videos: Tensor,
        generated_videos: Tensor,
    ) -> Dict[str, float]:
        """
        Compute all video quality metrics.
        
        Args:
            real_videos: Real videos (B, T, C, H, W)
            generated_videos: Generated videos (B, T, C, H, W)
        
        Returns:
            Dict of all quality metrics
        """
        results = {}
        
        # FVD
        results['fvd'] = self.compute_fvd(real_videos, generated_videos)
        
        # Frame-level metrics (sample frames)
        T = real_videos.shape[1]
        sample_idx = torch.linspace(0, T-1, min(T, 16)).long()
        
        real_frames = real_videos[:, sample_idx].flatten(0, 1)
        gen_frames = generated_videos[:, sample_idx].flatten(0, 1)
        
        # FID
        results['fid'] = self.compute_fid(real_frames, gen_frames)
        
        # LPIPS
        results['lpips'] = self.compute_lpips(gen_frames, real_frames)
        
        # PSNR
        results['psnr'] = self.compute_psnr(gen_frames, real_frames)
        
        # SSIM
        results['ssim'] = self.compute_ssim(gen_frames, real_frames)
        
        return results


class TemporalCoherenceMetrics:
    """
    Temporal Coherence Metrics
    
    Measures temporal consistency of generated videos:
    - Optical flow consistency
    - Pose temporal consistency
    - Hand trajectory smoothness
    - VMAF (perceptual video quality)
    """
    
    def __init__(
        self,
        device: str = 'cuda',
    ):
        self.device = device
        self.optical_flow_model = None
    
    def _load_optical_flow(self):
        """Load optical flow model."""
        if self.optical_flow_model is not None:
            return
        
        try:
            from torchvision.models.optical_flow import raft_large
            self.optical_flow_model = raft_large(pretrained=True).to(self.device).eval()
        except ImportError:
            pass
    
    @torch.no_grad()
    def compute_optical_flow(
        self,
        videos: Tensor,
    ) -> Tensor:
        """
        Compute optical flow between consecutive frames.
        
        Args:
            videos: Video tensor (B, T, C, H, W)
        
        Returns:
            Flow tensor (B, T-1, 2, H, W)
        """
        self._load_optical_flow()
        
        B, T, C, H, W = videos.shape
        videos = videos.to(self.device)
        
        if self.optical_flow_model is None:
            # Fallback: simple frame difference
            return videos[:, 1:] - videos[:, :-1]
        
        flows = []
        for t in range(T - 1):
            frame1 = videos[:, t]
            frame2 = videos[:, t + 1]
            flow = self.optical_flow_model(frame1, frame2)[-1]
            flows.append(flow)
        
        return torch.stack(flows, dim=1)
    
    def compute_flow_consistency(
        self,
        videos: Tensor,
    ) -> float:
        """
        Compute optical flow consistency (smoothness).
        
        Args:
            videos: Video tensor (B, T, C, H, W)
        
        Returns:
            Flow consistency score (higher is smoother)
        """
        flows = self.compute_optical_flow(videos)
        
        # Compute flow acceleration (second derivative)
        flow_diff = flows[:, 1:] - flows[:, :-1]
        
        # Lower acceleration = more consistent motion
        acceleration_magnitude = torch.sqrt((flow_diff ** 2).sum(dim=2))
        mean_acceleration = acceleration_magnitude.mean()
        
        # Convert to consistency score (inverse relationship)
        consistency = 1.0 / (1.0 + mean_acceleration.item())
        
        return consistency
    
    def compute_pose_temporal_consistency(
        self,
        poses: Tensor,
    ) -> Dict[str, float]:
        """
        Compute pose temporal consistency metrics.
        
        Args:
            poses: Pose keypoints (B, T, num_joints, 3)
        
        Returns:
            Dict with stability and acceleration metrics
        """
        B, T, J, D = poses.shape
        
        # Velocity (first derivative)
        velocity = poses[:, 1:] - poses[:, :-1]
        velocity_magnitude = torch.sqrt((velocity ** 2).sum(dim=-1))
        
        # Acceleration (second derivative)
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        acceleration_magnitude = torch.sqrt((acceleration ** 2).sum(dim=-1))
        
        # Jerk (third derivative) - measures jitter
        jerk = acceleration[:, 1:] - acceleration[:, :-1]
        jerk_magnitude = torch.sqrt((jerk ** 2).sum(dim=-1))
        
        return {
            'pose_velocity_mean': velocity_magnitude.mean().item(),
            'pose_velocity_std': velocity_magnitude.std().item(),
            'pose_acceleration_mean': acceleration_magnitude.mean().item(),
            'pose_acceleration_std': acceleration_magnitude.std().item(),
            'pose_jerk_mean': jerk_magnitude.mean().item(),
            'pose_stability': 1.0 / (1.0 + jerk_magnitude.mean().item()),
        }
    
    def compute_hand_trajectory_smoothness(
        self,
        hand_keypoints: Tensor,
    ) -> Dict[str, float]:
        """
        Compute hand trajectory smoothness using 3D keypoint analysis.
        
        Args:
            hand_keypoints: Hand keypoints (B, T, 21, 3)
        
        Returns:
            Dict with smoothness metrics
        """
        B, T, K, D = hand_keypoints.shape
        
        # Compute velocities and accelerations
        velocity = hand_keypoints[:, 1:] - hand_keypoints[:, :-1]
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        
        # Compute smoothness using spectral analysis
        # High-frequency components indicate jitter
        fft_velocity = torch.fft.rfft(velocity, dim=1)
        fft_power = (fft_velocity.abs() ** 2).mean(dim=(0, 2, 3))
        
        # Ratio of low to high frequency power
        mid_point = len(fft_power) // 2
        low_freq_power = fft_power[:mid_point].sum()
        high_freq_power = fft_power[mid_point:].sum() + 1e-8
        
        smoothness_ratio = (low_freq_power / high_freq_power).item()
        
        return {
            'hand_velocity_mean': velocity.abs().mean().item(),
            'hand_acceleration_mean': acceleration.abs().mean().item(),
            'hand_smoothness_ratio': smoothness_ratio,
            'hand_trajectory_smoothness': 1.0 / (1.0 + acceleration.abs().mean().item()),
        }
    
    def compute_vmaf(
        self,
        reference_video: Tensor,
        distorted_video: Tensor,
    ) -> float:
        """
        Compute VMAF score.
        
        Args:
            reference_video: Reference video
            distorted_video: Distorted/generated video
        
        Returns:
            VMAF score (0-100, higher is better)
        """
        # VMAF requires external tool (libvmaf)
        # This is a placeholder that would call the actual VMAF computation
        # In practice, you would save videos to disk and use ffmpeg with libvmaf
        
        # Fallback: approximate with SSIM * 100
        if TORCHMETRICS_AVAILABLE:
            ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
            
            # Compute SSIM for sampled frames
            T = reference_video.shape[1]
            sample_idx = torch.linspace(0, T-1, min(T, 16)).long()
            
            ref_frames = reference_video[:, sample_idx].flatten(0, 1)
            dist_frames = distorted_video[:, sample_idx].flatten(0, 1)
            
            ssim_score = ssim(
                dist_frames.to(self.device),
                ref_frames.to(self.device)
            ).item()
            
            return ssim_score * 100
        
        return 0.0
    
    def compute_all(
        self,
        generated_videos: Tensor,
        reference_videos: Optional[Tensor] = None,
        poses: Optional[Tensor] = None,
        hand_keypoints: Optional[Tensor] = None,
    ) -> Dict[str, float]:
        """
        Compute all temporal coherence metrics.
        
        Args:
            generated_videos: Generated videos (B, T, C, H, W)
            reference_videos: Optional reference videos
            poses: Optional pose keypoints
            hand_keypoints: Optional hand keypoints
        
        Returns:
            Dict of all temporal metrics
        """
        results = {}
        
        # Flow consistency
        results['flow_consistency'] = self.compute_flow_consistency(generated_videos)
        
        # Pose metrics
        if poses is not None:
            pose_metrics = self.compute_pose_temporal_consistency(poses)
            results.update(pose_metrics)
        
        # Hand trajectory metrics
        if hand_keypoints is not None:
            hand_metrics = self.compute_hand_trajectory_smoothness(hand_keypoints)
            results.update(hand_metrics)
        
        # VMAF
        if reference_videos is not None:
            results['vmaf'] = self.compute_vmaf(reference_videos, generated_videos)
        
        return results


class EfficiencyMetrics:
    """
    Efficiency Metrics
    
    Measures computational efficiency:
    - Frames per second (FPS)
    - Neural Function Evaluations (NFE)
    - GPU memory consumption
    - FLOPs per frame
    """
    
    def __init__(
        self,
        device: str = 'cuda',
    ):
        self.device = device
    
    @torch.no_grad()
    def measure_inference_speed(
        self,
        model: nn.Module,
        input_batch: Dict[str, Tensor],
        num_warmup: int = 5,
        num_runs: int = 20,
    ) -> Dict[str, float]:
        """
        Measure inference speed.
        
        Args:
            model: Model to measure
            input_batch: Input batch
            num_warmup: Number of warmup runs
            num_runs: Number of timed runs
        
        Returns:
            Dict with timing metrics
        """
        model.eval()
        model.to(self.device)
        
        # Move inputs to device
        input_batch = {
            k: v.to(self.device) if torch.is_tensor(v) else v
            for k, v in input_batch.items()
        }
        
        # Warmup
        for _ in range(num_warmup):
            _ = model(**input_batch)
            torch.cuda.synchronize()
        
        # Timed runs
        times = []
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            
            output = model(**input_batch)
            
            torch.cuda.synchronize()
            end = time.perf_counter()
            
            times.append(end - start)
        
        times = np.array(times)
        
        # Compute FPS
        num_frames = input_batch.get('num_frames', 1)
        if torch.is_tensor(num_frames):
            num_frames = num_frames.item()
        
        fps = num_frames / times.mean()
        
        return {
            'inference_time_mean': times.mean(),
            'inference_time_std': times.std(),
            'fps': fps,
            'latency_ms': times.mean() * 1000,
        }
    
    def count_nfe(
        self,
        model: nn.Module,
    ) -> int:
        """
        Count Neural Function Evaluations.
        
        Args:
            model: Model (should have last_nfe attribute after inference)
        
        Returns:
            Number of NFE
        """
        if hasattr(model, 'last_nfe'):
            return model.last_nfe
        elif hasattr(model, 'biflow') and hasattr(model.biflow, 'last_nfe'):
            return model.biflow.last_nfe
        return 0
    
    def measure_memory(
        self,
        model: nn.Module,
        input_batch: Dict[str, Tensor],
    ) -> Dict[str, float]:
        """
        Measure GPU memory consumption.
        
        Args:
            model: Model to measure
            input_batch: Input batch
        
        Returns:
            Dict with memory metrics in MB
        """
        if not torch.cuda.is_available():
            return {'memory_allocated': 0, 'memory_reserved': 0}
        
        model.to(self.device)
        input_batch = {
            k: v.to(self.device) if torch.is_tensor(v) else v
            for k, v in input_batch.items()
        }
        
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        
        # Measure before
        mem_before = torch.cuda.memory_allocated()
        
        # Forward pass
        with torch.no_grad():
            _ = model(**input_batch)
        
        # Measure after
        mem_peak = torch.cuda.max_memory_allocated()
        mem_reserved = torch.cuda.memory_reserved()
        
        return {
            'memory_allocated_mb': (mem_peak - mem_before) / 1024 / 1024,
            'memory_peak_mb': mem_peak / 1024 / 1024,
            'memory_reserved_mb': mem_reserved / 1024 / 1024,
        }
    
    def estimate_flops(
        self,
        model: nn.Module,
        input_batch: Dict[str, Tensor],
    ) -> Dict[str, float]:
        """
        Estimate FLOPs for the model.
        
        Args:
            model: Model to analyze
            input_batch: Input batch
        
        Returns:
            Dict with FLOP estimates
        """
        try:
            from fvcore.nn import FlopCountAnalysis
            
            # Prepare inputs as tuple/dict for fvcore
            flops = FlopCountAnalysis(model, input_batch)
            total_flops = flops.total()
            
            num_frames = input_batch.get('num_frames', 1)
            if torch.is_tensor(num_frames):
                num_frames = num_frames.item()
            
            return {
                'total_gflops': total_flops / 1e9,
                'gflops_per_frame': total_flops / 1e9 / num_frames,
            }
        except ImportError:
            return {'total_gflops': 0, 'gflops_per_frame': 0}
    
    def compute_all(
        self,
        model: nn.Module,
        input_batch: Dict[str, Tensor],
    ) -> Dict[str, float]:
        """
        Compute all efficiency metrics.
        
        Args:
            model: Model to evaluate
            input_batch: Input batch
        
        Returns:
            Dict of all efficiency metrics
        """
        results = {}
        
        # Inference speed
        speed_metrics = self.measure_inference_speed(model, input_batch)
        results.update(speed_metrics)
        
        # NFE
        results['nfe'] = self.count_nfe(model)
        
        # Memory
        memory_metrics = self.measure_memory(model, input_batch)
        results.update(memory_metrics)
        
        # FLOPs
        flop_metrics = self.estimate_flops(model, input_batch)
        results.update(flop_metrics)
        
        return results
