
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphSAGELayer(nn.Module):

    def __init__(self, input_dim, output_dim):

        super().__init__()

        self.linear = nn.Linear(
            2 * input_dim,
            output_dim
        )

    def forward(self, x, A):

        neighbors = torch.matmul(A, x)

        combined = torch.cat(
            [x, neighbors],
            dim=-1
        )

        return self.linear(combined)


class TunableGraphSAGE(nn.Module):

    def __init__(
        self,
        input_dim=10,
        hidden=32,
        num_layers=2,
        dropout=0.0
    ):

        super().__init__()

        self.layers = nn.ModuleList()

        for i in range(num_layers):

            in_dim = input_dim if i == 0 else hidden

            self.layers.append(
                GraphSAGELayer(in_dim, hidden)
            )

        self.dropout = nn.Dropout(dropout)

        self.output = nn.Linear(hidden, 1)

    def forward(self, x, A):

        for layer in self.layers:

            x = F.relu(layer(x, A))

            x = self.dropout(x)

        return self.output(x).squeeze(-1)


class TunableMLP(nn.Module):

    def __init__(
        self,
        input_dim=10,
        hidden=32,
        num_layers=2,
        dropout=0.0
    ):

        super().__init__()

        layers = []

        for i in range(num_layers):

            in_dim = input_dim if i == 0 else hidden

            layers.extend([
                nn.Linear(in_dim, hidden),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])

        layers.append(nn.Linear(hidden, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, x, A=None):

        return self.net(x).squeeze(-1)
