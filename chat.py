import random
import json
import torch
import torch.nn.functional as F

# Import model and utility functions
from model import NeuralNet
from train import tokenize, stem, bag_of_words 

# --- 1. Load Data and Model ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load the saved data file
FILE = "data.pth"
data = torch.load(FILE)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data["all_words"]
tags = data["tags"]
model_state = data["model_state"]

# Re-initialize the model and load the state
model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval() # Set model to evaluation mode

# Load intents for responses
with open('intents.json', 'r') as json_data:
    intents = json.load(json_data)

# --- 2. Chat Loop ---
bot_name = "PyBot"
print(f"Let's chat! Type 'quit' to exit.")

while True:
    # Get user input
    sentence = input("You: ")
    if sentence == "quit":
        break

    # Preprocess input (tokenize, BoW)
    sentence = tokenize(sentence)
    X = bag_of_words(sentence, all_words)
    
    # Reshape X to be a tensor of shape [1, input_size]
    X = torch.from_numpy(X).unsqueeze(0).to(device)

    # Forward pass to get predictions
    output = model(X)
    
    # Convert raw scores (logits) to probabilities, then get the predicted class index
    probs = F.softmax(output, dim=1)
    
    # Get the index with the highest probability
    _, predicted = torch.max(probs, dim=1) 
    tag_index = predicted.item()

    # --- 3. Find and Print Response ---
    tag = tags[tag_index]
    
    # Check if the probability is high enough
    # If the max probability is below a threshold (e.g., 0.75), we assume the bot doesn't know.
    probability = probs[0][tag_index].item()

    if probability > 0.75:
        for intent in intents['intents']:
            if tag == intent["tag"]:
                # Pick a random response from the matching intent
                response = random.choice(intent['responses'])
                print(f"{bot_name}: {response}")
                break
    else:
        print(f"{bot_name}: I do not understand... Could you rephrase that?")