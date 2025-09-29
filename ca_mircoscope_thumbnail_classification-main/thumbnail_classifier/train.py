import torch
from torch import nn, optim, utils, distributed
import numpy as np
from sklearn.metrics import accuracy_score


def train(
    model: nn.Module,
    train_dl: utils.data.DataLoader,
    test_dl: utils.data.DataLoader,
    label_name: str,
    epochs: int,
    lr: int = 1e-5,
    patience=5,
    device="cuda",
    rank=-1,
):
    # Define the loss function
    criterion = nn.CrossEntropyLoss()

    # Define the optimizer
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Early stopping variables
    best_model = model
    best_accuracy = 0.0
    counter = 0

    # Train loop
    for epoch in range(epochs):
        train_loss = 0.0
        model.train()
        if rank >= 0:
            train_dl.sampler.set_epoch(epoch)

        for i, batch in enumerate(train_dl):

            images = batch["image"].to(device)

            # Zero the gradients
            optimizer.zero_grad(set_to_none=True)

            # Forward pass
            outputs = model(images)

            # Compute the loss
            loss = criterion(outputs, batch[label_name].to(device))

            # Backward pass
            loss.backward()

            # Update the weights
            optimizer.step()

            # Update the running loss
            train_loss += loss.item()
        train_loss /= len(train_dl)

        # Set the model to evaluation mode
        model.eval()
        test_loss = 0.0
        predictions = []
        labels = []
        with torch.no_grad():
            if rank >= 0:
                test_dl.sampler.set_epoch(epoch)
            for batch in test_dl:

                images = batch["image"].to(device)

                # Forward pass
                outputs = model(images)

                # Compute the loss
                loss = criterion(outputs, batch[label_name].to(device))

                # Update the running loss
                test_loss += loss.item()

                predictions.append(outputs.softmax(dim=-1).argmax(dim=-1).cpu().numpy())
                labels.append(batch[label_name].cpu().numpy())

        test_loss /= len(test_dl)

        # Convert predictions and labels to numpy arrays
        predictions = np.concatenate(predictions)
        labels = np.concatenate(labels)

        # Calculate accuracy
        accuracy = accuracy_score(labels, predictions)

        if rank >= 0:
            world_accuracy_sum = torch.tensor(accuracy, device=device)
            distributed.all_reduce(world_accuracy_sum, op=distributed.ReduceOp.SUM)

            if rank == 0:
                # Print the average loss for the epoch
                world_accuracy = world_accuracy_sum / distributed.get_world_size()
                print(
                    f"Epoch {epoch+1} - Train Loss: {train_loss}; Test Loss: {test_loss}; Accuracy: {world_accuracy}"
                )
        else:
            print(
                f"Epoch {epoch+1} - Train Loss: {train_loss}; Test Loss: {test_loss}; Accuracy: {accuracy}"
            )

        # Check for early stopping
        if accuracy <= best_accuracy:
            if counter >= patience:
                print(f"Early stopping! Best Accuracy: {best_accuracy}")
                break
            counter += 1
        else:
            best_model = model
            best_accuracy = accuracy
            counter = 0

    return best_model, accuracy
