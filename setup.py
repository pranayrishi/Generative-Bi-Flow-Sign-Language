from setuptools import setup, find_packages

setup(
    name="biflow-signvip",
    version="1.0.0",
    description="Generative Video Bi-Flow for Sign Language Production",
    author="BiFlow-SignViP Team",
    python_requires=">=3.10",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "torchdiffeq>=0.2.3",
        "lightning>=2.1.0",
        "opencv-python>=4.8.0",
        "transformers>=4.35.0",
        "wandb>=0.16.0",
        "hydra-core>=1.3.0",
        "einops>=0.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "flake8>=6.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "biflow-train=biflow_signvip.scripts.train:main",
            "biflow-infer=biflow_signvip.scripts.inference:main",
            "biflow-eval=biflow_signvip.scripts.evaluate:main",
        ],
    },
)
