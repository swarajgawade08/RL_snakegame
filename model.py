import torch
import torch.nn as nn
import torch.optim as optim
import os

class QNetwork(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        A simple feedforward neural network for Q-learning.
        """
        super(QNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
    
    def save_model(self, file_name: str = 'model.pth'):
        """ Save the model state to a file. """
        folder_path = './models'
        os.makedirs(folder_path, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(folder_path, file_name))

class QTrainer:
    def __init__(self, model: nn.Module, learning_rate: float, gamma: float):
        """
        Trainer class for Q-learning with an Adam optimizer and MSE loss.
        """
        self.model = model
        self.gamma = gamma
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()
    
    def train(self, state, action, reward, next_state, done):
        """
        Perform a single step of Q-learning training.
        """
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0) if len(state.shape) == 1 else torch.tensor(state, dtype=torch.float32)
        next_state = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0) if len(next_state.shape) == 1 else torch.tensor(next_state, dtype=torch.float32)
        action = torch.tensor(action, dtype=torch.long)
        reward = torch.tensor(reward, dtype=torch.float32)
        done = torch.tensor(done, dtype=torch.bool)
        
        pred = self.model(state)
        target = pred.clone()
        batch_indices = torch.arange(len(done))
        
        Q_new = reward.clone()
        if not done.any():
            Q_new += self.gamma * self.model(next_state).max(dim=1)[0]
        
        target[batch_indices, action] = Q_new
        
        loss = self.loss_fn(pred, target.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()