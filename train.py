import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
from nltk.stem.porter import PorterStemmer

# Import the model definition
from model import NeuralNet 

stemmer = PorterStemmer()

# --- NLP Helper Functions ---
def tokenize(sentence):
    """Split sentence into array of words/tokens"""
    return nltk.word_tokenize(sentence)

def stem(word):
    """Find the root form of a word"""
    return stemmer.stem(word.lower())

def bag_of_words(tokenized_sentence, words):
    """Create a Bag-of-Words vector"""
    # Stem each word
    sentence_words = [stem(word) for word in tokenized_sentence]
    # Initialize bag with 0 for each word
    bag = np.zeros(len(words), dtype=np.float32)
    for idx, w in enumerate(words):
        if w in sentence_words: 
            bag[idx] = 1 # Set 1 if word is in the sentence
    return bag

# --- 1. Load and Preprocess Data ---

with open('intents.json', 'r') as f:
    intents = json.load(f)

all_words = []
tags = []
xy = [] # list of (pattern_tokens, tag)

# Loop through each intent
for intent in intents['intents']:
    tag = intent['tag']
    tags.append(tag)
    for pattern in intent['patterns']:
        # Tokenize each word in the pattern
        w = tokenize(pattern)
        all_words.extend(w)
        xy.append((w, tag)) # Add to the training data list

# Remove punctuation and stem words
ignore_words = ['?', '!', '.', ',']
all_words = [stem(w) for w in all_words if w not in ignore_words]
# Get unique, sorted words and tags
all_words = sorted(list(set(all_words)))
tags = sorted(list(set(tags)))

# --- 2. Create Training Data (X and Y) ---

X_train = []
y_train = []
for (pattern_sentence, tag) in xy:
    # X: Bag of Words for each pattern
    bag = bag_of_words(pattern_sentence, all_words)
    X_train.append(bag)

    # Y: Numerical label for the tag
    label = tags.index(tag)
    y_train.append(label) # CrossEntropyLoss expects class indices

X_train = np.array(X_train)
y_train = np.array(y_train)


# --- 3. PyTorch Dataset and DataLoader ---

class ChatDataset(Dataset):
    def __init__(self):
        self.n_samples = len(X_train)
        self.x_data = torch.from_numpy(X_train)
        self.y_data = torch.from_numpy(y_train).type(torch.LongTensor)

    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.n_samples

# Hyperparameters
batch_size = 8
hidden_size = 8
learning_rate = 0.001
num_epochs = 1000
input_size = len(all_words)
output_size = len(tags)

dataset = ChatDataset()
train_loader = DataLoader(dataset=dataset,
                          batch_size=batch_size,
                          shuffle=True,
                          num_workers=0)

# --- 4. Instantiate Model, Loss, and Optimizer ---

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = NeuralNet(input_size, hidden_size, output_size).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# --- 5. Training Loop ---
print("Starting training...")
for epoch in range(num_epochs):
    for words, labels in train_loader:
        words = words.to(device)
        labels = labels.to(device)
        
        # Forward pass
        outputs = model(words)
        loss = criterion(outputs, labels)
        
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    if (epoch+1) % 100 == 0:
        print (f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

print(f'Final loss: {loss.item():.4f}')

# --- 6. Save Model Data ---

data = {
    "model_state": model.state_dict(),
    "input_size": input_size,
    "hidden_size": hidden_size,
    "output_size": output_size,
    "all_words": all_words,
    "tags": tags
}

FILE = "data.pth"
torch.save(data, FILE)

print(f'Training complete. Model saved to {FILE}')