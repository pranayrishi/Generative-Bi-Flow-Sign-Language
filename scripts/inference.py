#!/usr/bin/env python3
"""
Inference Script for Sign Language Video Generation

Usage:
    python scripts/inference.py --text "Hello, how are you?" --output output.mp4
    python scripts/inference.py --text_file inputs.txt --output_dir outputs/
"""

import argparse
import sys
from pathlib import Path
import time

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from biflow_signvip.models.biflow_signvip import BiFlowSignViP
from biflow_signvip.inference import BiFlowInference, InferenceConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Generate sign language videos")
    parser.add_argument("--model", type=str, default="checkpoints/final/model.pt",
                       help="Path to trained model")
    parser.add_argument("--text", type=str, help="Input text to translate")
    parser.add_argument("--text_file", type=str, help="File with input texts (one per line)")
    parser.add_argument("--output", type=str, default="output.mp4", help="Output video path")
    parser.add_argument("--output_dir", type=str, help="Output directory for batch processing")
    parser.add_argument("--num_frames", type=int, default=64, help="Number of frames to generate")
    parser.add_argument("--num_steps", type=int, default=10, help="ODE solver steps")
    parser.add_argument("--solver", type=str, default="euler",
                       choices=["euler", "heun", "rk4", "dopri5"])
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")
    return parser.parse_args()


def load_model(model_path: str, device: str):
    """Load trained model."""
    print(f"Loading model from {model_path}")
    
    if Path(model_path).exists():
        model, checkpoint = BiFlowSignViP.load_checkpoint(model_path, map_location=device)
    else:
        print("Model not found, creating new model for demo...")
        model = BiFlowSignViP()
    
    model.to(device).eval()
    return model


def get_tokenizer():
    """Get text tokenizer."""
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
        return tokenizer
    except ImportError:
        print("Warning: transformers not installed, using placeholder tokenizer")
        return None


def generate_single(
    pipeline: BiFlowInference,
    text: str,
    output_path: str,
    args,
):
    """Generate video for single text input."""
    print(f"\nGenerating video for: '{text}'")
    print(f"  Frames: {args.num_frames}, Steps: {args.num_steps}, Solver: {args.solver}")
    
    start_time = time.perf_counter()
    
    video = pipeline.generate_from_text(
        text=text,
        num_frames=args.num_frames,
        num_steps=args.num_steps,
        solver=args.solver,
    )
    
    elapsed = time.perf_counter() - start_time
    
    # Save video
    pipeline.save_video(video, output_path, fps=args.fps)
    
    stats = pipeline.get_inference_stats()
    print(f"  Generated in {elapsed:.2f}s ({stats['fps']:.1f} FPS)")
    print(f"  NFE: {stats['nfe']}, Output: {output_path}")
    
    return video


def generate_batch(
    pipeline: BiFlowInference,
    texts: list,
    output_dir: str,
    args,
):
    """Generate videos for multiple texts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nGenerating {len(texts)} videos...")
    
    total_time = 0
    for i, text in enumerate(texts):
        output_path = output_dir / f"output_{i:04d}.mp4"
        
        start_time = time.perf_counter()
        video = pipeline.generate_from_text(
            text=text,
            num_frames=args.num_frames,
            num_steps=args.num_steps,
            solver=args.solver,
        )
        elapsed = time.perf_counter() - start_time
        total_time += elapsed
        
        pipeline.save_video(video, str(output_path), fps=args.fps)
        
        print(f"  [{i+1}/{len(texts)}] '{text[:50]}...' -> {output_path.name} ({elapsed:.2f}s)")
    
    print(f"\nTotal time: {total_time:.2f}s, Average: {total_time/len(texts):.2f}s per video")


def run_benchmark(pipeline: BiFlowInference, args):
    """Run inference benchmark."""
    print("\n" + "="*60)
    print("INFERENCE BENCHMARK")
    print("="*60)
    
    test_text = "Hello, how are you today?"
    
    print(f"Test text: '{test_text}'")
    print(f"Frames: {args.num_frames}, Steps: {args.num_steps}")
    print(f"Solver: {args.solver}")
    print("-"*60)
    
    results = pipeline.benchmark(
        num_runs=10,
        warmup_runs=3,
        text=test_text,
    )
    
    print(f"Mean time: {results['mean_time']:.3f}s ± {results['std_time']:.3f}s")
    print(f"Min time: {results['min_time']:.3f}s")
    print(f"Max time: {results['max_time']:.3f}s")
    print(f"FPS: {results['fps']:.1f}")
    print("-"*60)
    
    # Test different solvers
    print("\nSolver Comparison:")
    for solver in ["euler", "heun", "rk4"]:
        pipeline.config.solver_type = solver
        
        times = []
        for _ in range(5):
            start = time.perf_counter()
            _ = pipeline.generate_from_text(test_text, solver=solver)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        
        avg_time = sum(times) / len(times)
        fps = args.num_frames / avg_time
        print(f"  {solver:10s}: {avg_time:.3f}s ({fps:.1f} FPS)")
    
    # Test different step counts
    print("\nStep Count Impact:")
    for steps in [1, 3, 5, 10, 20]:
        times = []
        for _ in range(3):
            start = time.perf_counter()
            _ = pipeline.generate_from_text(test_text, num_steps=steps, solver="euler")
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        
        avg_time = sum(times) / len(times)
        fps = args.num_frames / avg_time
        print(f"  {steps:2d} steps: {avg_time:.3f}s ({fps:.1f} FPS)")


def main():
    args = parse_args()
    
    print("="*60)
    print("BIFLOW-SIGNVIP INFERENCE")
    print("="*60)
    
    # Load model
    model = load_model(args.model, args.device)
    tokenizer = get_tokenizer()
    
    # Create inference config
    config = InferenceConfig(
        num_frames=args.num_frames,
        num_ode_steps=args.num_steps,
        solver_type=args.solver,
        temperature=args.temperature,
        num_beams=args.num_beams,
        fps=args.fps,
        device=args.device,
    )
    
    # Create pipeline
    pipeline = BiFlowInference(model, config, tokenizer)
    
    # Run benchmark if requested
    if args.benchmark:
        run_benchmark(pipeline, args)
        return
    
    # Generate videos
    if args.text_file:
        with open(args.text_file, 'r') as f:
            texts = [line.strip() for line in f if line.strip()]
        
        output_dir = args.output_dir or "outputs"
        generate_batch(pipeline, texts, output_dir, args)
        
    elif args.text:
        generate_single(pipeline, args.text, args.output, args)
        
    else:
        # Demo mode
        print("\nDemo mode - generating sample video...")
        demo_text = "Hello, nice to meet you."
        generate_single(pipeline, demo_text, args.output, args)
    
    print("\nDone!")


if __name__ == "__main__":
    main()
