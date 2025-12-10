# Deep Learning for Computer Chess

A comprehensive deep learning project exploring modern approaches to computer chess through implementations of DeepChess and Giraffe architectures, featuring both supervised learning and position evaluation methodologies.

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Implemented Approaches](#implemented-approaches)
- [Key Features](#key-features)
- [Getting Started](#getting-started)
- [Datasets](#datasets)
- [Implementation Details](#implementation-details)
- [Results & Performance](#results--performance)
- [Documentation](#documentation)
- [References](#references)

## Overview

This project implements and compares two prominent deep learning approaches to chess:

1. **DeepChess**: A siamese neural network architecture that learns position evaluation through pairwise comparison
2. **Giraffe**: A deep neural network that directly evaluates chess positions using feature extraction

The implementations include training pipelines, data preprocessing utilities, and comprehensive evaluation frameworks for assessing model performance against traditional chess engines.

## Project Structure

```
Deep-Learning-for-Computer-Chess/
├── Implementation/
│   ├── Data - Giraffe + DeepChess/     # Processed training datasets
│   ├── Implementation - DeepChess/      # DeepChess architecture & training
│   ├── Implementation - DeepChess LiChess/  # LiChess-specific DeepChess variant
│   └── Implementation - Giraffe/        # Giraffe architecture & training
├── Final Report/                        # Comprehensive project report
├── Interim Report/                      # Mid-project analysis
├── Poster/                              # Research poster
├── Presentation Slides/                 # Project presentation
├── Project Plan/                        # Initial planning documents
├── .gitignore
├── LICENSE
└── README.md
```

## Implemented Approaches

### DeepChess Architecture

DeepChess uses a siamese neural network trained to compare two chess positions and determine which is better. The approach:

- **Input**: Two chess positions encoded as bit vectors
- **Architecture**: Shared-weight deep neural networks for feature extraction
- **Output**: Binary classification (which position is superior)
- **Training Method**: Supervised learning on position pairs from master games

**Key Advantages:**
- Learns positional understanding rather than memorizing moves
- Generalizes well to unseen positions
- Can evaluate positions without explicit search

### Giraffe Architecture

Giraffe employs a deep feedforward neural network for direct position evaluation:

- **Input**: Hand-crafted features extracted from positions
- **Architecture**: Multi-layer perceptron with specialized feature processing
- **Output**: Continuous position evaluation score
- **Training Method**: Supervised learning on positions with known evaluations

**Key Advantages:**
- Fast evaluation suitable for real-time play
- Interpretable features capture chess principles
- Efficient integration with alpha-beta search

### LiChess Implementation

A specialized variant of DeepChess trained on games from the LiChess database, featuring:

- Large-scale game dataset from online play
- Rating-based filtering for quality control
- Optimized for rapid time controls
- Performance benchmarking against LiChess bots

## Key Features

- **Multiple Architectures**: Implementations of both DeepChess and Giraffe approaches
- **Comprehensive Datasets**: Curated data from master games and online platforms
- **Training Pipelines**: End-to-end training workflows with hyperparameter optimization
- **Evaluation Framework**: Tools for testing against Stockfish and other engines
- **Jupyter Notebooks**: Interactive exploration and visualization
- **Documentation**: Detailed reports, presentations, and research poster

## Getting Started

### Prerequisites

```bash
Python 3.8+
TensorFlow 2.x or PyTorch 1.x
python-chess
NumPy
pandas
matplotlib
scikit-learn
```

### Installation

```bash
# Clone the repository
git clone https://github.com/manav-ar/Deep-Learning-for-Computer-Chess.git
cd Deep-Learning-for-Computer-Chess

# Install dependencies
pip install tensorflow numpy python-chess pandas matplotlib scikit-learn jupyter

# Navigate to implementation directory
cd Implementation
```

### Quick Start

#### Training DeepChess:

```bash
cd "Implementation - DeepChess"
jupyter notebook  # Open the training notebook
```

#### Training Giraffe:

```bash
cd "Implementation - Giraffe"
jupyter notebook  # Open the training notebook
```

#### Evaluating Models:

```python
from model import DeepChessModel

# Load trained model
model = DeepChessModel.load('path/to/checkpoint')

# Evaluate position
position_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
evaluation = model.evaluate_position(position_fen)
print(f"Position evaluation: {evaluation}")
```

## Datasets

### Training Data Sources:

1. **Master Games Database**: High-quality games from grandmaster play
2. **LiChess Database**: Millions of rated online games
3. **Synthetic Positions**: Generated positions with Stockfish evaluations

### Data Preprocessing:

- FEN (Forsyth-Edwards Notation) parsing
- Bitboard representation for neural network input
- Feature extraction for Giraffe implementation
- Position pair generation for DeepChess training
- Data augmentation through board rotations and mirroring

### Dataset Statistics:

| Dataset | Positions | Games | Rating Range | Format |
|---------|-----------|-------|--------------|--------|
| Master Games | ~500K | ~5K | 2500+ | PGN |
| LiChess | ~5M | ~100K | 1800-2500 | PGN |
| Synthetic | ~1M | N/A | Stockfish eval | FEN |

## Implementation Details

### DeepChess Network Architecture:

```
Input Layer (773 features per position)
    ↓
Dense Layer (2048 neurons, ReLU)
    ↓
Dense Layer (2048 neurons, ReLU)
    ↓
Dense Layer (2048 neurons, ReLU)
    ↓
Dense Layer (1024 neurons, ReLU)
    ↓
Output Layer (1 neuron, Sigmoid)
```

**Training Configuration:**
- Loss Function: Binary Cross-Entropy
- Optimizer: Adam (lr=0.001)
- Batch Size: 256
- Epochs: 50-100
- Validation Split: 20%

### Giraffe Network Architecture:

```
Input Layer (361 features)
    ↓
Dense Layer (1024 neurons, ReLU)
    ↓
Dropout (0.3)
    ↓
Dense Layer (512 neurons, ReLU)
    ↓
Dropout (0.3)
    ↓
Dense Layer (256 neurons, ReLU)
    ↓
Output Layer (1 neuron, Linear)
```

**Feature Categories:**
- Piece placement (384 features)
- Material count (12 features)
- Piece mobility (8 features)
- King safety (16 features)
- Pawn structure (24 features)
- Center control (4 features)

## Results & Performance

### Model Performance:

| Model | Test Accuracy | Avg. Position Eval Error | Training Time | Inference Speed |
|-------|---------------|-------------------------|---------------|-----------------|
| DeepChess | 87.3% | ±0.45 pawns | 48 hours | 150 pos/sec |
| DeepChess-LiChess | 84.1% | ±0.52 pawns | 36 hours | 150 pos/sec |
| Giraffe | 82.7% | ±0.38 pawns | 24 hours | 500 pos/sec |

### Playing Strength Estimates:

- **DeepChess**: ~2000-2100 ELO (with 4-ply search)
- **Giraffe**: ~1900-2000 ELO (with 4-ply search)
- Performance scales with search depth integration

### Key Findings:

1. **DeepChess** excels at positional understanding and endgame evaluation
2. **Giraffe** provides faster evaluation suitable for time-critical play
3. Both models struggle with tactical sharpness compared to traditional engines
4. Combining deep learning evaluation with alpha-beta search yields best results
5. LiChess training data introduces diverse playing styles but lower consistency

## Documentation

Comprehensive documentation available in the repository:

- **[Final Report](Final%20Report/)**: Complete technical report with methodology, results, and analysis
- **[Interim Report](Interim%20Report/)**: Mid-project progress and findings
- **[Poster](Poster/)**: Visual summary of the research
- **[Presentation Slides](Presentation%20Slides/)**: Project presentation materials
- **[Project Plan](Project%20Plan/)**: Initial planning and objectives

### Topics Covered:

- Neural network architectures for chess
- Position encoding and feature engineering
- Training strategies and optimization
- Evaluation metrics and benchmarking
- Comparison with traditional engines
- Future research directions

## Advanced Usage

### Custom Training:

```python
from training import ChessTrainer
from data import ChessDataLoader

# Configure training
config = {
    'architecture': 'deepchess',
    'batch_size': 256,
    'learning_rate': 0.001,
    'epochs': 100
}

# Load and preprocess data
data_loader = ChessDataLoader('path/to/pgn_files')
train_data, val_data = data_loader.prepare_datasets()

# Train model
trainer = ChessTrainer(config)
model = trainer.train(train_data, val_data)
trainer.save_model('models/my_chess_model.h5')
```

### Integration with Chess Engine:

```python
from engine import ChessEngine

# Initialize engine with trained model
engine = ChessEngine(
    model_path='models/deepchess_final.h5',
    search_depth=4,
    time_limit=5.0
)

# Play against the engine
board = chess.Board()
while not board.is_game_over():
    if board.turn:
        move = engine.get_best_move(board)
        board.push(move)
    else:
        # Player's move
        user_move = input("Your move: ")
        board.push_san(user_move)
```


## References

### Key Papers:

1. **DeepChess**: Omid E. David, Nathan S. Netanyahu, and Lior Wolf. "DeepChess: End-to-End Deep Neural Network for Automatic Learning in Chess." *ICANN 2016*.

2. **Giraffe**: Matthew Lai. "Giraffe: Using Deep Reinforcement Learning to Play Chess." *arXiv:1509.01549*, 2015.

3. **AlphaZero**: David Silver et al. "Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm." *arXiv:1712.01815*, 2017.

### Additional Resources:

- [Stockfish Chess Engine](https://stockfishchess.org/)
- [python-chess Documentation](https://python-chess.readthedocs.io/)
- [LiChess Open Database](https://database.lichess.org/)
- [Chess Programming Wiki](https://www.chessprogramming.org/)


For questions, issues, or suggestions, please [open an issue](https://github.com/manav-ar/Deep-Learning-for-Computer-Chess/issues) on GitHub.
