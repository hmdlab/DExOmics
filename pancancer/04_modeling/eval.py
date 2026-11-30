import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PANCANCER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PANCANCER_ROOT))

from path_config import get_paths
from network import *
from utils.data_tool import *
from utils.model_utils import *

parser = argparse.ArgumentParser(description="Evaluation")

parser.add_argument("--data-root", type=str)
parser.add_argument("--workspace", type=str)

parser.add_argument(
    "-p", "--project",
    type=str,
    required=True,
    choices=["pancanatlas", "pcawg"]
)

parser.add_argument("-n", "--epoch", type=int, default=100)
parser.add_argument("-reg", "--l2_reg", type=float, default=0.01)

args = parser.parse_args()

project = args.project
epoch = args.epoch
l2_reg = args.l2_reg

paths = get_paths(
    project,
    data_root=args.data_root,
    workspace=args.workspace
)

outloc = Path(paths["model"]) / f"reg{l2_reg}"
if not outloc.exists():
    raise FileNotFoundError(f"Model directory not found: {outloc}")
if not (outloc / "best_model.pth").exists():
    raise FileNotFoundError(f"Checkpoint not found: {outloc / 'best_model.pth'}")
outloc = str(outloc) + "/"

deg_data_file = str(paths["expression"])
mRNA_data_loc = str(paths["rna_features"]) + "/"
promoter_data_loc = str(paths["promoter_features"]) + "/"
params_file = str(paths["params"])

train_names = str(paths["train_split"])
val_names = str(paths["val_split"])
test_names = str(paths["test_split"])

# ENCODE data preparation
y_train, y_val, y_test, x_mRNA_train, x_mRNA_val, x_mRNA_test, x_promoter_train, x_promoter_val, x_promoter_test = prep_ml_data_split(
    deg_data_file=deg_data_file,
    mRNA_data_loc=mRNA_data_loc,
    promoter_data_loc=promoter_data_loc,
    train_file=train_names,
    val_file=val_names,
    test_file=test_names,
    outloc=outloc)
y_train_numeric = y_train.drop(columns=['Name'])
y_val_numeric = y_val.drop(columns=['Name'])
y_test_numeric = y_test.drop(columns=['Name'])

# Batch initialization -------------------------------------------------------------------
val_steps, val_batches = batch_iter(x_mRNA_val.values[:,1],
                                    x_promoter_val.values[:,1],
                                    y_val_numeric.values,
                                    batch_size=len(y_val_numeric),
                                    shuffle=False)

test_steps, test_batches = batch_iter(x_mRNA_test.values[:,1],
                                      x_promoter_test.values[:,1],
                                      y_test_numeric.values,
                                      batch_size=len(y_test_numeric),
                                      shuffle=False)

# Load hyper-parameters -------------------------------------------------------------------
with open(params_file) as f:
    params = json.load(f) 
    
# Loss function
criterion = nn.MSELoss()

# Define device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Evaluation on val set
best_model = interactome_CNN(params)
best_model.load_state_dict(torch.load(outloc+"best_model.pth"))
val_pcor, val_loss, val_actual, val_pred= evaluate(best_model, val_steps, val_batches, criterion, device)
print('Best model on Val: PCOR={:.4f}, LOSS={:.4f}'.format(val_pcor, val_loss))

# Evaluation on test set
test_data_dir = Path(paths["metrics"])
test_data_dir.mkdir(parents=True, exist_ok=True)
test_data_dir = str(test_data_dir) + "/"

test_pcors = []
test_losses = []
with open(test_data_dir+'evaluation.csv', 'w') as file:
    print('Testing for reg'+str(l2_reg), file=file)
    for i in range(epoch):
        model = interactome_CNN(params)
        model.load_state_dict(torch.load(outloc+"epoch"+str(i+1)+".pth"))
        # Evaluate the model on the test data
        test_pcor, test_loss, test_actual, test_pred = evaluate(model, test_steps, test_batches, criterion, device)
        test_pcors.append(test_pcor)
        test_losses.append(test_loss)
        print('Test {}/{}: PCOR={:.4f}, LOSS={:.4f}'.format(i+1, epoch, test_pcor, test_loss),
              file=file)
        
    # Performance of the best model with the highest val ACC
    test_pcor, test_loss, test_actual, test_pred = evaluate(best_model, test_steps, test_batches, criterion, device)
    print('Best model on Test: POCR={:.4f}, LOSS={:.4f}'.format(test_pcor, test_loss), file=file)


# Save actual and predicted gene expression values to text files
np.savetxt(os.path.join(test_data_dir, 'actual.txt'), test_actual, delimiter='\t')
np.savetxt(os.path.join(test_data_dir, 'prediction.txt'), test_pred, delimiter='\t')

# Save gene IDs
x_mRNA_test['Name'].to_csv(os.path.join(test_data_dir, 'geneid.txt'), header=False, index=False, sep='\t')

# Optionally gzip the output files
os.system(f"gzip -f {os.path.join(test_data_dir, 'actual.txt')}")
os.system(f"gzip -f {os.path.join(test_data_dir, 'prediction.txt')}")
os.system(f"gzip -f {os.path.join(test_data_dir, 'geneid.txt')}")


# Visualization --------------------------------------------------------------------------
plot_dir = Path(paths["plots"]) / f"{project}_pretrained"
plot_dir.mkdir(parents=True, exist_ok=True)

plt.figure()
plt.plot(np.arange(1, epoch + 1), test_pcors)
plt.title("PCOR over epochs")
plt.xlabel("Epoch")
plt.ylabel("PCOR")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    plot_dir / "test_AUCs.png",
    dpi=300
)