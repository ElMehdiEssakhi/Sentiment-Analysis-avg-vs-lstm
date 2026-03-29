import torch
import torch.nn as nn
import pandas as pd
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset
from collections import Counter

def tokenize(text):
    return text.lower().split()
def make_vocab(dataset, vocab_size=10000):
    c=Counter()
    for text in dataset: 
        c.update(tokenize(text))
    vocab = {word: i+2 for i, (word, _) in enumerate(c.most_common(vocab_size))}
    vocab["<PAD>"] = 0
    vocab["<UNK>"] = 1
    return vocab,len(vocab)

def encode(text,vocab,max_len):
    tokens = tokenize(text)
    encoded = [vocab.get(word, vocab["<UNK>"]) for word in tokens]
    """PyTorch expects all tensors in the batch to have the same shape
    Also for mean pooling over seq_len, each sentence must have a consistent sequence length, 
    otherwise the averaging is inconsistent"""
    if len(encoded) < max_len:
        encoded += [vocab["<PAD>"]] * (max_len - len(encoded)) 
    else:
        encoded = encoded[:max_len]
    return torch.tensor(encoded, dtype=torch.long)

def data_pipline(path,review_max_length,vocab_size):
    dataset = pd.read_csv(path)
    dataset['label'] = dataset["sentiment"].map({
        "positive": 1,
        "negative": 0
    })
    dataset.drop(columns=["sentiment"], inplace=True)
    dataset_train, dataset_test = train_test_split(dataset, test_size=0.2, random_state=42)
    # 1. Build vocabulary and encode reviews
    vocab,len_vocab = make_vocab(dataset_train["review"], vocab_size)
    dataset_train["encoded"] = dataset_train["review"].apply(encode, max_len=review_max_length, vocab=vocab)
    dataset_test["encoded"] = dataset_test["review"].apply(encode, max_len=review_max_length, vocab=vocab)
    X_train = torch.stack(dataset_train["encoded"].to_list())
    y_train = torch.tensor(dataset_train["label"].to_list(), dtype=torch.long)
    X_test = torch.stack(dataset_test["encoded"].to_list())
    y_test = torch.tensor(dataset_test["label"].to_list(), dtype=torch.long)
    # 2. Create DataLoaders
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=32)
    return train_loader, test_loader,vocab ,len_vocab

class SentimentModel(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc = nn.Linear(embed_dim, 2)  # 2 classes: positive / negative

    def forward(self, x):
        # x shape: (batch_size, seq_len)
        x = self.embedding(x)       # (batch_size, seq_len, embed_dim)
        x = x.mean(dim=1)           # average pooling → (batch_size, embed_dim)
        x = self.fc(x)              # (batch_size, 2)
        return x

class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3
        )
        
        self.fc = nn.Linear(hidden_dim, 1)  

    def forward(self, x):
        x = self.embedding(x)  # (batch, seq_len, embed_dim)
        
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Take last hidden state
        out = h_n[-1]  # (batch, hidden_dim)
        
        out = self.fc(out)  # (batch, 1)
        
        return out
    
def makeSentimentLSTM(vocab_size, embed_dim, hidden_dim,num_layers=1):
    return SentimentLSTM(vocab_size, embed_dim, hidden_dim, num_layers)

def makeSentimentModel(vocab_size, embed_dim):
    return SentimentModel(vocab_size, embed_dim)

def basic_pipeline(train_loader, test_loader,model, epoch_num):
    # 3. Define model, loss, optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # 4. Train model
    for epoch in range(epoch_num):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            output = model(x)             # forward
            loss = criterion(output, y)   # compute loss
            loss.backward()               # backprop
            optimizer.step()              # update weights
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")
    # 5. Evaluate model
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for review, label in test_loader:
            output = model(review)
            preds = torch.max(output, 1)[1]
            correct += (preds == label).sum().item()
            total += label.size(0)
    print("Test accuracy:", (correct/total)*100, "%")
    return model, (correct/total)

def classify_review(model, review, vocab,max_len):
    model.eval()
    with torch.no_grad():
        output = model(encode(review,vocab,max_len).unsqueeze(0))  # encode and add batch dimension
        _, predicted = torch.max(output, 1)
    return "positive review" if predicted.item() else "negative review"

def classify_review_lstm(model, review, vocab,max_len):
    model.eval()
    with torch.no_grad():
        output = model(encode(review,vocab,max_len).unsqueeze(0))  # encode and add batch dimension
        predicted = (torch.sigmoid(output) > 0.5).long()  # Binary classification
    return "positive review" if predicted.item() else "negative review"