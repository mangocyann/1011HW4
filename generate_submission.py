import os
import torch
from load_data import load_t5_data
from t5_utils import initialize_model
from train_t5 import test_inference

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

class Args:
    def __init__(self):
        self.finetune = True
        self.checkpoint_dir = 'checkpoints/ft_experiments/my_finetuning_experiment'
        self.test_batch_size = 32

args = Args()

# Load test data
print("Loading test data...")
_, _, test_loader = load_t5_data(32, args.test_batch_size)

# Load best model
print("Loading best model...")
model = initialize_model(args)
checkpoint_path = os.path.join(args.checkpoint_dir, 'best_model.pt')

model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
print(f"✓ Model loaded from {checkpoint_path}")

model.eval()

# Generate test predictions with correct naming for Gradescope
model_sql_path = 't5_ft_experiment_test.sql'
model_record_path = 't5_ft_experiment_test.pkl'

print("\nGenerating test predictions...")
test_inference(args, model, test_loader, model_sql_path, model_record_path)

print(f"\n{'='*60}")
print(f"GRADESCOPE SUBMISSION FILES READY!")
print(f"{'='*60}")
print(f"File 1: {model_sql_path}")
print(f"File 2: {model_record_path}")
print(f"{'='*60}")
print("\nSubmit these two files to Gradescope.")