import torch
import torch.nn as nn

class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(NeuralNet, self).__init__()
        # Three fully connected (Linear) layers
        self.l1 = nn.Linear(input_size, hidden_size)   # Input layer
        self.l2 = nn.Linear(hidden_size, hidden_size)  # Hidden layer
        self.l3 = nn.Linear(hidden_size, num_classes)  # Output layer
        self.relu = nn.ReLU()  # Activation function

    def forward(self, x):
        # 1. Input -> Hidden 1, activate with ReLU
        out = self.l1(x)
        out = self.relu(out)

        # 2. Hidden 1 -> Hidden 2, activate with ReLU
        out = self.l2(out)
        out = self.relu(out)

        # 3. Hidden 2 -> Output (raw scores)
        out = self.l3(out)
        # Note: We don't apply Softmax here, as nn.CrossEntropyLoss 
        # (used in train.py) includes Softmax internally.
        return out


if __name__ == '__main__':
    # Simple test to check dimensions
    input_size = 100
    hidden_size = 8
    num_classes = 5
    model = NeuralNet(input_size, hidden_size, num_classes)

    # Simulate a batch of 1 input vector
    dummy_input = torch.randn(1, input_size) 
    output = model(dummy_input)

    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")  # Should be [1, 5]



