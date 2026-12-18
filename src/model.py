import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphSAGELayer(nn.Module):

    def __init__(self, input_dim, output_dim):

        super().__init__()

        self.linear = nn.Linear(
            2 * input_dim, output_dim
        )

    def forward(self, x, A):

        neighbors = torch.matmul(A, x)

        combined = torch.cat(
            [x, neighbors], dim=-1
        )

        return self.linear(combined)


class GraphSAGE(nn.Module):

    def __init__(self, input_dim=10, hidden=32):

        super().__init__()

        self.sage1 = GraphSAGELayer(
            input_dim, hidden
        )

        self.sage2 = GraphSAGELayer(
            hidden, hidden
        )

        self.output = nn.Linear(hidden, 1)

    def forward(self, x, A):

        x = F.relu(self.sage1(x, A))
        x = F.relu(self.sage2(x, A))

        return self.output(x).squeeze(-1)


class MLP(nn.Module):

    def __init__(self, input_dim=10, hidden=32):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x, A=None):

        return self.net(x).squeeze(-1)
