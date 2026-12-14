# The architecture is adapted from M2SFE-tiny in the SigDA GitHub repository,
# with further structural simplifications to make the model more lightweight.
# Repository: https://github.com/HantongXING/SigDA

import torch.nn as nn

class GNET(nn.Module):  
    def __init__(self,tokensize=64):
      super(GNET,self).__init__()
      self.tokensize=tokensize

      self.encoder = nn.Sequential(
            nn.Conv1d(in_channels=2, out_channels=16,
                      kernel_size=3, padding=1, stride=1),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(),
            nn.Conv1d(in_channels=16, out_channels=64,
                      kernel_size=3, padding=1, stride=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Conv1d(in_channels=64, out_channels=128,
                      kernel_size=3, padding=1, stride=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(),

        )

      self.Rnn = nn.LSTM(128, 128, num_layers=2, batch_first=True)
      
      self.head = nn.Sequential(
          nn.Linear(in_features=128, out_features=256),
          nn.BatchNorm1d(256),
          nn.LeakyReLU(),
          nn.Linear(in_features=256, out_features=128))
      
      for m in self.modules():
          if isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(m.weight)
          elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
    
    def forward(self, x):
      x = self.tokenize(x,token_size=self.tokensize)
      B,T,C,L = x.shape

      x = x.contiguous().view(-1, 2, L)
      x1=self.encoder(x)
      seq = x1.permute(0, 2, 1)   
      out, (h_n, c_n) = self.Rnn(seq) 
      feat = out[:, -1, :]  
      projection = self.head(feat)
      projection = projection.view(B,T,-1)
      feat = feat.view(B,-1)
      return feat, projection
    
    def tokenize(self,iq_seq, token_size=None):
      iq_seq = iq_seq.transpose(1, 2)  # [B, 128, 2]
      B, L, C = iq_seq.shape
      if token_size==None: token_size=L
      num_tokens = L // token_size
      iq_seq = iq_seq[:, :num_tokens*token_size, :]
      tokens = iq_seq.reshape(B, num_tokens, token_size,C).transpose(2, 3)
      return tokens
