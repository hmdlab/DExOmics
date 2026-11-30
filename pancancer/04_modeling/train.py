import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PANCANCER_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PANCANCER_ROOT))

from path_config import get_paths
from network import interactome_CNN
from utils.data_tool import *
from utils.model_utils import *

parser = argparse.ArgumentParser(description="Training")

parser.add_argument("--data-root", type=str)
parser.add_argument("--workspace", type=str)

parser.add_argument(
    "-p", "--project",
    type=str,
    required=True,
    choices=["pancanatlas", "pcawg"]
)

parser.add_argument("-bs", "--batch_size", type=int, default=10)
parser.add_argument("-n", "--epoch", type=int, default=100)
parser.add_argument("-lr", "--lr", type=float, default=0.001)
parser.add_argument("-step", "--step_size", type=int, default=50)
parser.add_argument("-reg", "--l2_reg", type=float, default=0.01)

args = parser.parse_args()

project = args.project
batch_size = args.batch_size
epochs = args.epoch
lr = args.lr
step_size = args.step_size
l2_reg = args.l2_reg

paths = get_paths(
    project,
    data_root=args.data_root,
    workspace=args.workspace
)

outloc = Path(paths["model"]) / f"reg{l2_reg}"
outloc.mkdir(parents=True, exist_ok=True)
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
# print('Train length:', len(y_train))
# print('Val length:', len(y_val))
# print('Test length:', len(y_test))
# print('mRNA features:', x_mRNA_train.values[:,1][0].shape)
# print('promoter features:', x_promoter_train.values[:,1][0].shape)
# print('Train mRNA genes:', len(x_mRNA_train['Name']))
# print('Train promoter genes:', len(x_promoter_train['Name']))
# print(y_train.values[:,1:][0])
# print(y_train.columns)
# print(y_train.values[:,1:].shape[1])
# print("-------------------------------------------")
y_train_numeric = y_train.drop(columns=['Name'])
y_val_numeric = y_val.drop(columns=['Name'])
y_test_numeric = y_test.drop(columns=['Name'])

# Batch initialization -------------------------------------------------------------------
train_steps, train_batches = batch_iter(x_mRNA_train.values[:,1],
                                        x_promoter_train.values[:,1],
                                        y_train_numeric.values,
                                        batch_size=batch_size,
                                        shuffle=True)

val_steps, val_batches = batch_iter(x_mRNA_val.values[:,1],
                                    x_promoter_val.values[:,1],
                                    y_val_numeric.values,
                                    batch_size=batch_size,
                                    shuffle=True)

# Load hyper-parameters -------------------------------------------------------------------
with open(params_file) as f:
    params = json.load(f) 

# Paramters for network structure
params['n_feature_mRNA']=x_mRNA_train.values[:,1][0].shape[0]
params['n_feature_promoter']=x_promoter_train.values[:,1][0].shape[0]
params['n_out'] = y_train.values[:,1:].shape[1]

# Save updated parameters back to the original file
with open(params_file, 'w') as f:
    json.dump(params, f, indent=4)

# Set up MLP model, loss function and optimizer -------------------------------------------------------------------
# Set up the MLP model[[]]
model = interactome_CNN(params)

# Loss function
criterion = nn.MSELoss()

# Set up optimizer
optimizer = optim.Adam(model.parameters(), lr=lr) # ajust learning rate (lr)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)

# Define device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Train and evaluate the MLP model on the validation set -------------------------------------------------------------------
num_epochs = epochs
train_losses = []
val_losses = []
val_pcors = []
epoch_idx = 0
best_val_loss = float('inf')
for epoch in range(num_epochs):
    epoch_idx += 1
    model.train() # Set up training mode
    running_loss = 0.0 # Initialize loss
    y_train_true = []
    y_train_scores = []
    
    data_iter = iter(train_batches)
    for i in range(train_steps): # Iterations
        X = next(data_iter)
        x_mRNA = X[0][0]
        x_mRNA = x_mRNA.view(x_mRNA.shape[0], 1, x_mRNA.shape[1], x_mRNA.shape[2]).to(device) # batch_size*channel*height*width
        x_promoter = X[0][1]
        x_promoter = x_promoter.view(x_promoter.shape[0], 1, x_promoter.shape[1], x_promoter.shape[2]).to(device)
        labels = X[1].to(device)
        optimizer.zero_grad()
        outputs = model(x_mRNA, x_promoter) # =model.forward(inputs)
        y_train_true.extend(labels.cpu().numpy())
        y_train_scores.extend(outputs.detach().numpy())
        loss = criterion(outputs, labels)
        l2_loss = model.l2_loss() * l2_reg
        loss_sum = loss + l2_loss
        if epoch >= 1:
            loss_sum.backward() # Backpropogation
            optimizer.step() # Update parameters
                
        # Update the running loss and predictions
        running_loss += loss.item()
        
    # Calculate overall loss and AUC-ROC of an epoch
    epoch_loss = running_loss / train_steps
    
    # Append the epoch loss to the lists of training losses
    train_losses.append(epoch_loss)
    
    # Update the learning rate scheduler
    scheduler.step()
    
    # Print the epoch number and loss
    print('Epoch {}/{}: train loss={:.4f}'.format(epoch+1, num_epochs, epoch_loss))
    
    # Evaluate the finally updated model from training on the val set
    val_pcor, val_loss, val_actual, val_pred = evaluate(model, val_steps, val_batches, criterion, device)
    
    # Append performance metrics of the val set
    val_pcors.append(val_pcor)
    val_losses.append(val_loss)
    
    print('Epoch {}/{}: val pcor={:.4f}, val loss={:.4f}'.format(epoch+1, num_epochs, val_pcor, val_loss))
    
    # Save the latest best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), outloc+'best_model.pth')
    
    # Save the model of the epoch
    torch.save(model.state_dict(), outloc+'epoch'+str(epoch_idx)+'.pth')    

print('Best Val PCOR: {:.4f}'.format(max(val_pcors)))

# Visualization -------------------------------------------------------------------
#Plotting
# Training loss vs. Validation loss
reg_value = str(l2_reg)

folder_path = Path(paths["plots"]) / f"{project}_pretrained"
folder_path.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.figsize"] = (8, 6)
plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Loss", fontsize=12)
plt.legend()

plt.savefig(
    folder_path / f"train_val_loss_reg{reg_value}.png",
    dpi=300,
    bbox_inches="tight"
)