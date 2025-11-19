import torch
import torch.nn as nn
import pytorch_lightning as pl
import torch.nn.functional as F

class LSTMForecast(pl.LightningModule):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2,
                 lr=1e-3, horizon=1, bidirectional=False):
        super().__init__()
        self.save_hyperparameters()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            dropout=dropout if num_layers>1 else 0.0,
                            batch_first=True, bidirectional=bidirectional)
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, horizon)
        self.lr = lr

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        yhat = self.fc(last)
        return yhat

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = F.mse_loss(y_hat, y)
        self.log('train_mse', loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = F.mse_loss(y_hat, y)
        self.log('val_mse', loss, prog_bar=True)
        return {'val_loss': loss, 'y': y, 'y_hat': y_hat}

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5)
        return {'optimizer': opt, 'lr_scheduler': {'scheduler': sched, 'monitor': 'val_mse'}}
