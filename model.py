"""
Fashion-MNIST Classifier in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_fashion_mnist
import tempfile
import urllib.request

import numpy as np
import torch

def load_fashion_mnist(n_train=10000, n_test=2000):
    # TODO: download the four idx gz files once, parse with np.frombuffer, return float tensors in 0-1 and int64 labels.
    base_url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"

    files = {
        "train_images": "train-images-idx3-ubyte.gz",
        "train_labels": "train-labels-idx1-ubyte.gz",
        "test_images": "t10k-images-idx3-ubyte.gz",
        "test_labels": "t10k-labels-idx1-ubyte.gz"
    }

    temp_dir = tempfile.gettempdir()
    data = {}

    for key, filename in files.items():
        file_path = os.path.join(temp_dir, filename)

        if not os.path.exists(file_path):
            urllib.request.urlretrieve(base_url+filename, file_path)

        with gzip.open(file_path, "rb") as f:
            raw_data = f.read()

        
        if "images" in key:
            data[key] = np.frombuffer(
                raw_data, dtype = np.uint8, offset=16
            ).reshape(-1,28, 28)
        else:
            data[key] = np.frombuffer(
                raw_data, dtype = np.uint8, offset=8
            )

    X_train = torch.tensor(
        data["train_images"][:n_train], dtype=torch.float32
    ) / 255.0

    y_train = torch.tensor(
        data["train_labels"][:n_train], dtype=torch.int64
    )

    X_test = torch.tensor(
        data["test_images"][:n_test], dtype=torch.float32
    ) / 255.0

    y_test = torch.tensor(
        data["test_labels"][:n_test], dtype=torch.int64
    )


    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test
    }

# Step 2 - FashionDataset
class FashionDataset(Dataset):
    def __init__(self, X, y, mean=0.2860, std=0.3530):
        # TODO: store X, y, mean, std
        self.X = X
        self.y = y
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        # TODO: ((X[i] - mean) / std, y[i])
        norm = (self.X[i] - self.mean) / self.std
        return (norm, self.y[i])

# Step 3 - make_loaders
def make_loaders(data, batch_size=64, val_size=2000, seed=42):
    # TODO: last val_size training images -> validation; seeded shuffled train loader; return loaders + sizes.
    X_train = data["X_train"]
    y_train = data["y_train"]

    X_test = data["X_test"]
    y_test = data["y_test"]

    #split the data into train and validation 
    X_train_split = X_train[:-val_size]
    y_train_split = y_train[:-val_size]

    X_val = X_train[-val_size:]
    y_val = y_train[-val_size:]

    # Create Dataset objects
    train_data = FashionDataset(X_train_split, y_train_split)
    val_data = FashionDataset(X_val, y_val)
    test_data = FashionDataset(X_test, y_test)

    #random generator for Reproduction
    generator = torch.Generator().manual_seed(seed)

    #Dataloader
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
    )

    return {
        "train":train_loader,
        "val":val_loader,
        "test":test_loader,
        "sizes":(
            len(train_data),
            len(val_data),
            len(test_data)
        )
    }

# Step 4 - MLP
class MLP(nn.Module):
    def __init__(self, hidden1=300, hidden2=100, n_classes=10):
        super().__init__()
        # TODO: fc1 (784 -> hidden1), fc2 (hidden1 -> hidden2), out (hidden2 -> n_classes)
        self.fc1 = nn.Linear(784, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.out = nn.Linear(hidden2, n_classes)

    def forward(self, x):
        # TODO: flatten, ReLU after fc1 and fc2, return logits
        x = x.view(x.size(0), -1) # flatten
        # Linear(784, hidden1) -> ReLU -> Linear(hidden1, hidden2) -> ReLU -> Linear(hidden2, n_classes)
        x = self.fc1(x) 
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = self.out(x)

        return x

def count_parameters(model):
    # TODO: number of trainable parameters as an int
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

# Step 5 - train_one_epoch
def train_one_epoch(model, loader, loss_fn, optimizer):
    # TODO: model.train(); per batch: zero_grad, forward, loss, backward, step; return mean batch loss.
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, label in loader:

        # Forward propagation
        output = model(images)

        #calculate loss
        loss = loss_fn(output, label)

        # Reset gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        #calculate loss and energy
        total_loss += loss.item() * images.size(0)

        prediction = output.argmax(dim=1)
        correct += (prediction == label).sum().item()
        total += label.size(0)


    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss

# Step 6 - evaluate
def evaluate(model, loader, loss_fn):
    # TODO: eval mode + no_grad; return (mean loss over examples, accuracy) as floats.

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            
            # Forward propagation
            outputs = model(images)

            # Calculate batch loss
            loss = loss_fn(outputs, labels)

            # Accumulate summed loss
            total_loss += loss.item() * images.size(0)

            # Calculate correct predictions
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)


    avg_loss = total_loss / total
    accuracy = correct / total

    return float(avg_loss), float(accuracy)

# Step 7 - fit (not yet solved)
# TODO: implement

# Step 8 - lr_range_test (not yet solved)
# TODO: implement

# Step 9 - random_search (not yet solved)
# TODO: implement

# Step 10 - test_accuracy (not yet solved)
# TODO: implement

# Step 11 - save_model (not yet solved)
# TODO: implement

# Step 12 - predict_classes (not yet solved)
# TODO: implement

