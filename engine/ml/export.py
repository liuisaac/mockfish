#!/usr/bin/env python3
"""
Export PyTorch chess model to ONNX format with both WDL and move predictions
Usage: python export_model_to_onnx.py
"""

import torch
import torch.nn as nn
import math
import sys

# ============================================
# Model Definition (must match training)
# ============================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)]

class ChessTransformer(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_layers=6, dim_feedforward=1024, predict_moves=False):
        super().__init__()

        self.predict_moves = predict_moves
        self.input_proj = nn.Linear(18, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=64)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        hidden_size = max(128, d_model // 2)
        self.shared_fc = nn.Sequential(
            nn.Linear(d_model * 64, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # WDL head
        self.wdl_head = nn.Linear(hidden_size, 3)

        # Move head
        if predict_moves:
            self.move_head = nn.Linear(hidden_size, 4096)

    def forward(self, x, return_moves=False):
        batch_size = x.size(0)
        x = x.view(batch_size, 64, 18)
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = x.reshape(batch_size, -1)
        x = self.shared_fc(x)

        wdl_logits = self.wdl_head(x)
        wdl_log_probs = torch.log_softmax(wdl_logits, dim=1)

        if self.predict_moves and return_moves:
            move_logits = self.move_head(x)
            return wdl_log_probs, move_logits

        return wdl_log_probs

def create_model(device='cuda', size='medium', predict_moves=True):
    configs = {
        'tiny': {'d_model': 64, 'nhead': 4, 'num_layers': 2, 'dim_feedforward': 256},
        'small': {'d_model': 128, 'nhead': 4, 'num_layers': 3, 'dim_feedforward': 512},
        'medium': {'d_model': 192, 'nhead': 6, 'num_layers': 4, 'dim_feedforward': 768},
        'large': {'d_model': 256, 'nhead': 8, 'num_layers': 6, 'dim_feedforward': 1024}
    }

    config = configs[size]
    model = ChessTransformer(**config, predict_moves=predict_moves)
    return model.to(device)

# ============================================
# Export Script
# ============================================

class ExportWrapper(nn.Module):
    """Wrapper to make the model ONNX-export friendly"""
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, x):
        # Always return both outputs for ONNX
        wdl_log_probs, move_logits = self.model(x, return_moves=True)
        return wdl_log_probs, move_logits

def main():
    print("=" * 60)
    print("Chess Model ONNX Export")
    print("=" * 60)
    
    # Configuration
    MODEL_PATH = 'model.pt'  # Changed from best_model.pt
    OUTPUT_PATH = 'model.onnx'
    MODEL_SIZE = 'large'
    
    # Check if CUDA is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Load checkpoint
    print(f"\nLoading checkpoint from: {MODEL_PATH}")
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    except FileNotFoundError:
        print(f"ERROR: Could not find {MODEL_PATH}")
        print("Make sure best_model.pt is in the current directory")
        sys.exit(1)
    
    # Create model
    print(f"Creating {MODEL_SIZE} model with move predictions...")
    model = create_model(device, size=MODEL_SIZE, predict_moves=True)
    
    # Load weights
    print("Loading model weights...")
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Wrap model for export
    print("Wrapping model for ONNX export...")
    export_model = ExportWrapper(model)
    export_model.eval()
    
    print(f"Model info from checkpoint:")
    print(f"  - Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"  - Stage: {checkpoint.get('stage', 'unknown')}")
    print(f"  - Val Loss: {checkpoint.get('val_loss', 'unknown'):.4f}")
    print(f"  - WDL Acc: {checkpoint.get('wdl_acc', 'unknown'):.4f}")
    print(f"  - Move Acc: {checkpoint.get('move_acc', 'unknown'):.4f}")
    
    # Create dummy input
    print("\nPreparing for export...")
    dummy_input = torch.randn(1, 64, 18).to(device)
    
    # Test forward pass
    print("Testing forward pass...")
    with torch.no_grad():
        wdl_out, move_out = export_model(dummy_input)
        print(f"  - WDL output shape: {wdl_out.shape}")
        print(f"  - Move output shape: {move_out.shape}")
    
    # Export to ONNX
    print(f"\nExporting to ONNX: {OUTPUT_PATH}")
    
    with torch.no_grad():
        torch.onnx.export(
            export_model,
            dummy_input,  # Just the input tensor, no tuple
            OUTPUT_PATH,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['board'],
            output_names=['wdl_logits', 'move_logits'],
            dynamic_axes={
                'board': {0: 'batch_size'},
                'wdl_logits': {0: 'batch_size'},
                'move_logits': {0: 'batch_size'}
            },
            verbose=False
        )
    
    print("✓ Export successful!")
    
    # Verify the exported model
    print("\nVerifying exported model...")
    try:
        import onnx
        onnx_model = onnx.load(OUTPUT_PATH)
        onnx.checker.check_model(onnx_model)
        
        print("Model verification:")
        print(f"  - Inputs: {[i.name for i in onnx_model.graph.input]}")
        print(f"  - Outputs: {[o.name for o in onnx_model.graph.output]}")
        print("✓ ONNX model is valid!")
        
    except ImportError:
        print("  (Skipping verification - onnx package not installed)")
    except Exception as e:
        print(f"  Warning: Verification failed: {e}")
    
    print("\n" + "=" * 60)
    print("Export complete!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"1. Copy {OUTPUT_PATH} to your Go project directory")
    print(f"2. Update your Go code to use the new model")
    print(f"3. Run: go run . -model={OUTPUT_PATH}")

if __name__ == "__main__":
    main()