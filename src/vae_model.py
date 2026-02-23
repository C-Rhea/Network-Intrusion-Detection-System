import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=2, hidden_dims=[64, 32]):
        super(VAE, self).__init__()
        
        # Encoder
        modules = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            modules.append(nn.Linear(in_dim, h_dim))
            modules.append(nn.ReLU())
            in_dim = h_dim
        
        self.encoder_body = nn.Sequential(*modules)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1], latent_dim)

        # Decoder
        modules = []
        self.decoder_input = nn.Linear(latent_dim, hidden_dims[-1])
        
        hidden_dims.reverse()
        # [32, 64]
        
        in_dim = hidden_dims[0]
        for i in range(len(hidden_dims) - 1):
             modules.append(nn.Linear(in_dim, hidden_dims[i+1]))
             modules.append(nn.ReLU())
             in_dim = hidden_dims[i+1]
             
        self.decoder_body = nn.Sequential(*modules)
        self.final_layer = nn.Linear(hidden_dims[-1], input_dim)

    def encode(self, x):
        result = self.encoder_body(x)
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        return mu, log_var

    def reparameterize(self, mu, log_var):
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def decode(self, z):
        result = self.decoder_input(z)
        result = F.relu(result) # Match activation 
        result = self.decoder_body(result)
        result = self.final_layer(result)
        return torch.sigmoid(result) # Inputs are 0-1

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        return self.decode(z), mu, log_var

class LightweightVAE(VAE):
    def __init__(self, input_dim, latent_dim=2):
        # Smaller hidden dims
        super(LightweightVAE, self).__init__(input_dim, latent_dim, hidden_dims=[32, 16])

def loss_function(recon_x, x, mu, log_var):
    # BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    # Using MSE as per original plan for better sensitivity
    MSE = F.mse_loss(recon_x, x, reduction='sum')
    
    # 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())

    return MSE + KLD
