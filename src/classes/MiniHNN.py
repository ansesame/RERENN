import torch
import torch.nn as nn
import torch.nn.functional as F

class MiniHNN(nn.Module):
    def __init__(self, x_pos, aggregation_block=True):
        super().__init__()
        self.x_pos = x_pos  # List of lists, each sublist contains indices for a branch
        self.aggregation_block = aggregation_block

        # Create a branch for each group of variable positions
        branches = nn.ModuleList()
        for pos in x_pos: # Hemisferios y Trends con la misma estructura
            branch_stack = nn.Sequential(
                nn.Linear(len(pos), 128),
                nn.ReLU(),
                nn.Linear(128, 512),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(512, 512),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1)
            )
            branches.append(branch_stack)
        self.branches = branches

        # TODO: Separar agregación entre corto plazo y todo lo demás para extraer lo que sería largo plazo
        if self.aggregation_block:
            self.aggregation = nn.Sequential(
                nn.Linear(len(x_pos)//2, 16), # Asumo que todos los grupos tienen trends
                nn.ReLU(),
                nn.Linear(16, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 16),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(16, 1)
            )
        

    def forward(self, X):
        # Iterar por rama
        out_branch = []
        for i, pos in enumerate(self.x_pos):
            x_branch = X[:, pos]                  # Select input columns for this branch
            #print(x_branch.shape, "Shape of x_branch for branch", i)
            out = self.branches[i](x_branch)      # Pass through branch
            out_branch.append(out)

        # Sacar tendencias, aplicar abs Y guardar gaps
        # SE ASUME QUE LA PRIMERA MITAD SON GAPS Y LA SEGUNDA MITAD SON TENDENCIAS
        trends = [torch.abs(out_t).clone() for out_t in out_branch[len(out_branch)//2:]] # Assuming trends are the second half of the output
        gaps = [out_t.clone() for out_t in out_branch[:len(out_branch)//2]] # Assuming gaps are the first half of the output
        
        num_groups = len(out_branch) // 2
        comp_aux = [torch.mul(out_branch[i], out_branch[i + num_groups]) for i in range(num_groups)] # Initialize list for components
        components = torch.hstack(comp_aux)
        #print("Components shape:", components.shape)

        if self.aggregation_block:
            yhat = self.aggregation(components).squeeze(-1) # Aplanar dimensión para que sea igual a la suma
        else:
            yhat = torch.sum(components, dim=1)
        #print("yhat shape:", yhat.shape)

        # Organize to return
        trends = torch.hstack(trends)
        gaps = torch.hstack(gaps)
        
        results = [yhat, components, trends, gaps]
        return  results
