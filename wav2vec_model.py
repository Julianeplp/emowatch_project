import torch
import torch.nn as nn

class EmotionClassifier(nn.Module):
    """
    Neural network classifier for emotion recognition from audio features.
    Takes concatenated mean and max pooled embeddings as input.
    """
    def __init__(self, input_dim=1024, num_classes=7):
        super(EmotionClassifier, self).__init__()
        # We concatenate Mean Pooling + Max Pooling -> 1024 * 2 = 2048
        combined_dim = input_dim * 2 
        
        self.net = nn.Sequential(
            nn.Linear(combined_dim, 1024), 
            nn.BatchNorm1d(1024),          
            nn.LeakyReLU(0.1),             
            nn.Dropout(0.3),               
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.25),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.net(x)
