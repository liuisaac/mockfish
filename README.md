# Chess Bot - Transformer Distillation

A chess engine using knowledge distillation from Stockfish.

## Quick Start (Windows)

1. Run setup:
   ```
   setup.bat
   ```

2. Activate environment:
   ```
   venv\Scripts\activate
   ```

3. Generate training data:
   ```
   python generate_data.py --games 1000
   ```

4. Train model:
   ```
   python train.py --data data\positions.npz --epochs 50
   ```

5. Test:
   ```
   python play.py --model checkpoints\best.pt --games 100
   ```

## Files

- model.py - Transformer architecture
- utils.py - Board encoding
- generate_data.py - Create dataset from Stockfish
- train.py - Training loop
- play.py - Test against Stockfish
