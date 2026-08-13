import torch
import torch.nn as nn

class CnnRnn(torch.nn.Module): 

    def __init__(self, rnn_dim=None, KS=None, num_layers=None, dropout=None, n_targ=None, bidirectional=None, in_channels=None):
        super().__init__()
        
        self.preprocessing_conv = nn.Conv1d(in_channels=in_channels,
                                           out_channels=in_channels,
                                           kernel_size=KS,
                                           stride=KS)
        self.lstm_1 = nn.GRU(input_size=in_channels, hidden_size=rnn_dim, 
                           num_layers =num_layers,
                            bidirectional=bidirectional, 
                            dropout=dropout)
        self.num_layers = num_layers
        self.rnn_dim = rnn_dim
        
        self.dropout = nn.Dropout(dropout)
        if bidirectional:
            mult = 2
        else: 
            mult = 1
        self.mult = mult
        self.dense = nn.Linear(rnn_dim*mult, n_targ)
        
    def forward(self, x): 
        # x comes in bs, t, c
        x = x.contiguous().permute(0, 2, 1)
        # now bs, c, t
        x = self.preprocessing_conv(x)
        # x = F.relu(x)
        x = self.dropout(x)
        x = x.contiguous().permute(2, 0, 1)
        # now t, bs, c
        _ , x = self.lstm_1(x)
        x = x.contiguous().view(self.num_layers, self.mult, -1, self.rnn_dim)
        x = x[-1] # Only care about the output at the final layer.
        # (2, bs, rnn_dim)
        
        x= x.contiguous().permute(1, 0, 2)
        x = x.contiguous().view(x.shape[0], -1)
        x = self.dropout(x)
        out = self.dense(x)
        return out