"""
This is a utils file that contains the classes
"""

import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric_temporal.nn.recurrent import TGCN


# Define the GATv2-based GNN model
class GATv2Model(nn.Module):
    """
    Class for the finetuning model
    """

    def __init__(
        self,
        input_dim,
        edge_in_dim,
        hidden_dim_1,
        hidden_dim_2,
        hidden_dim_3,
        output_dim,
        heads,
    ):
        """
        3-layer GAT model
        Inputs:
          input_dim: The input dimension of the graph object
          edge_in_dim: Edge dimension of the graph object
          hidden_dim_1: First hidden dimension (embedding)
          hidden_dim_2: Second hidden dimension (embedding)
          hidden_dim_3: Third hidden dimension (embedding)
          output_dim: The output dimension
          heads: Number of heads in GAT, default 1
        """
        super(GATv2Model, self).__init__()
        self.gat1 = GATv2Conv(
            input_dim, hidden_dim_1, heads=heads, concat=True, edge_dim=edge_in_dim
        )  # First layer
        self.gat2 = GATv2Conv(
            hidden_dim_1 * heads,
            hidden_dim_2,
            heads=1,
            concat=True,
            edge_dim=edge_in_dim,
        )  # Second layer
        self.gat3 = GATv2Conv(
            hidden_dim_2, hidden_dim_3, heads=1, concat=False, edge_dim=edge_in_dim
        )  # Third layer

        self.linear = torch.nn.Linear(hidden_dim_3, output_dim)

    def forward(self, x, edge_index, edge_attr):
        """
        Forward pass
        Input:
          x: Node features
          edge_index: edge index of the graph object
          edge_attr: Edge weights
        Output:
          y: The transformed output
          h: embeddings/hidden layer
        """
        x = F.relu(self.gat1(x, edge_index, edge_attr))
        x = F.relu(self.gat2(x, edge_index, edge_attr))
        h = F.relu(self.gat3(x, edge_index, edge_attr))
        y = self.linear(h)
        return y, h

    def mask_nodes(self, x, mask_ratio, test_indices):
        """
        Masking nodes/genes for training
        Input:
          x: Node features
          mask_ratio: Proportion of genes that need to be masked
          test_indices: The indicies of the test set
        Output:
          masked_x: The masked node features
          mask_indices: indices of the masked genes/nodes
        """
        num_nodes = x.size(0)
        mask_size = int(mask_ratio * num_nodes)
        mask_indices = random.sample(range(num_nodes), mask_size)
        mask_indices = list(set(mask_indices) | set(test_indices))
        # print(mask_indices)
        masked_x = x.clone()
        masked_x[mask_indices] = 0  # Zero out features for masked nodes
        # print("# Nodes to be masked: ",len(mask_indices))
        # print(masked_x)
        return masked_x, mask_indices

    def edge_attributes(self, gex, ndarray_2d, n=15):
        """
        Makes the vector for the edge attributes
        Input:
          gex: Gene expression matrix
          ndarray_2d: 2-d array of gene expression
          n: Number of samples to be predicted
        Output:
          edge_attr: The edge attributes
          smps1: samples that were chosen
        """
        # Randomly pick n samples
        sample_list = list(range(0, gex.shape[1]))
        smps1 = random.sample(sample_list, n)
        # print(smps1)
        smps2 = [x + gex.shape[1] for x in smps1]
        # print(smps2)
        smps = smps1 + smps2
        smps.sort()
        # print(smps)

        # Selection of edge attributes
        z = ndarray_2d[:, smps]
        z = z.astype(float)  # casting at float32
        # print(z.shape)
        edge_attr = torch.from_numpy(z)
        #edge_attr.shape
        return edge_attr, smps1

    def y_values(self, gex_2d, smp_indices):
        """
        Makes the vector for the the y-values
        Input:
          gex: Gene expression matrix
          smp_indices: indices for a subset of samples
        Output:
          y: The y-values
        """
        # Selection of edge attributes
        z = gex_2d[:, smp_indices]
        z = z.astype(float)  # casting at float32
        # print(z.shape)
        y = torch.from_numpy(z)
        return y


class FeatureEng:
    """
    Class for functions for preparing data to be used as input to the temporal model
    """

    def __init__(self):
        # Empty
        pass

    def concatenate_columns_as_list_nodes(self, df):
        """
        Concatenates all columns of a dataframe and outputs as a list
        Input:
          df: DataFrame containing numeric values
        Output:
          df: dataframe with a single column
        """
        arr = []
        for i in range(0, len(df)):
            arr.append(list(df.iloc[i].values))
        df["gex_vec"] = arr
        df.drop(df.columns[0:-1], axis=1, inplace=True)
        df.reset_index(inplace=True)
        return df

    def append_to_feat(self, df1, df2):
        """
        Appends 2 columns in a dataframe
        Input:
          df1: DataFrame -1
          df2: DataFrame -2
        Output:
          df: dataframe the appended columns
        """
        df = df1.merge(df2, on="gene_index", how="inner")
        df["node_embd"] = df["embd"] + df["gex_vec"]
        return df

    def scaled_mean(self, df, gex_column="gex_vec", embd_col="embd"):
        """
        Computes the scaled mean of the gex and the embedding vector
        Input:
            df: DataFrame
            gex_column: column cortresponding to the gene expression vectors
            embd: column corresponding to the embedding vectors
        Output:
            df: List of the scaled mean
        """

        # Function to compute the result for a single row
        x = torch.tensor(df[gex_column], dtype=torch.float32)
        y = torch.tensor(df[embd_col], dtype=torch.float32)
        return [(x * b).mean().item() for b in y]  # Compute the averages

    def concatenate_columns_as_list_edges(self, df):
        """
        Appends 2 columns in a dataframe
        Input:
          df1: DataFrame -1
          df2: DataFrame -2
        Output:
          df: dataframe the appended columns
        """
        arr = []
        for i in range(0, len(df)):
            arr.append(list(df.iloc[i].values))
        df["embd"] = arr
        df.drop(df.columns[0:-1], axis=1, inplace=True)
        df.reset_index(inplace=True)
        # df.rename(columns={'index':'gene_index'}, inplace=True)
        return df

    def construct_edge_index(self, edge_index, df):
        """
        Modifying edge indexes using a dataframe
        Input:
          edge_index: original edge index
          df: Dataframe with gene identifiers
        Output:
          edge index
        """
        edge_index = edge_index[["source_index", "target_index"]]
        edge_index = edge_index.merge(
            df, left_on="source_index", right_on="gene_index", how="inner"
        )
        edge_index.rename(columns={"embd": "source_vec"}, inplace=True)
        edge_index.drop("gene_index", axis=1, inplace=True)
        edge_index = edge_index.merge(
            df, left_on="target_index", right_on="gene_index", how="inner"
        )
        edge_index.rename(columns={"embd": "target_vec"}, inplace=True)
        edge_index.drop("gene_index", axis=1, inplace=True)
        edge_index.sort_values(
            by=["source_index", "target_index"], ascending=[True, True], inplace=True
        )
        # edge_index['edge_embd'] = edge_index['source_vec'] + edge_index['target_vec']
        # edge_index.drop(['source_vec', 'target_vec'], axis=1, inplace=True)
        return edge_index

    # Function to calculate Euclideam Similarity
    def euclidean_similarity(self, df, col1, col2):
        """
        Computes similarity based on euclidean distance
        Input:
          col1: list-1
          col2: list-2
        Output:
          list
        """

        arr1 = np.array(df[col1].tolist())
        arr2 = np.array(df[col2].tolist())
        df["distance"] = np.linalg.norm(arr1 - arr2, axis=1)
        # Converting distance to a similarity measure
        dist_vec = df["distance"].values
        normalized_distance = dist_vec / max(dist_vec)
        similarity = 1 - normalized_distance
        return similarity

    def create_edge_index(self, df):
        """
        Creates an edge index tensor from a DataFrame with source and target indices.

        Args:
            df: Pandas DataFrame with two columns: 'source' and 'target'.

        Returns:
            torch.Tensor: Edge index tensor of shape (2, num_edges).  Returns None if
                         the input DataFrame is invalid.
        """

        if not isinstance(df, pd.DataFrame):
            print("Error: Input must be a Pandas DataFrame.")
            return None

        if not {"source_index", "target_index"}.issubset(df.columns):
            print("Error: DataFrame must contain 'source' and 'target' columns.")
            return None

        try:
            source_nodes = torch.tensor(df["source_index"].values, dtype=torch.long)
            target_nodes = torch.tensor(df["target_index"].values, dtype=torch.long)

            edge_index = torch.stack([source_nodes, target_nodes], dim=0)
            return edge_index
        except TypeError:
            print("Error: Source and target columns must contain integer indices.")
            return None
        except (
            Exception
        ) as e:  # Catch any other potential errors during tensor creation
            print(f"An unexpected error occurred: {e}")
            return None


class RecurrentGCN(torch.nn.Module):
    """
    Mask is applied upfront
    """

    def __init__(self, node_in_channels, node_out_channels, output_dim):
        super(RecurrentGCN, self).__init__()
        self.recurrent = TGCN(
            in_channels=node_in_channels, out_channels=node_out_channels
        )
        self.linear = torch.nn.Linear(node_out_channels, output_dim)

    def forward(self, x, edge_index, edge_weight, prev_hidden_state):
        """
        Makes the forward pass
        """
        h = F.relu(self.recurrent(x, edge_index, edge_weight, prev_hidden_state))
        y = self.linear(h)
        return y, h

    # Training function
    def train_model(
        self,
        model,
        data_loader,
        optimizer,
        criterion,
        mask_tensor,
        hidden_state,
        device,
    ):
        """
        Training of the model
        Input:
          model: model object
          data_loader: Data loader object
          optimizer: Optimized that is being used
          criterion: Loss function
          mask_tensor: Tensor that indicates masking of genes
          hidden_state: Hidden state computed from the forward pass
          device: Hardware device
        Output:
          mean_loss
        """
        model.train()
        total_loss = 0
        for data in data_loader:
            data = data.to(device)
            mask_tensor = mask_tensor.to(device)
            optimizer.zero_grad()
            data.x[~mask_tensor.bool()] = 0
            out, hidden_state = model(
                data.x, data.edge_index, data.edge_attr, hidden_state
            )
            # Mask the loss calculation
            loss = criterion(out[mask_tensor.bool()], data.y[mask_tensor.bool()])
            # print(loss)
            total_loss = total_loss + loss
            # print(total_loss)
        mean_loss = total_loss / len(data_loader)
        mean_loss.backward()
        optimizer.step()
        # total_loss += loss.item()
        return mean_loss
        # return total_loss / len(data_loader)

    def mask_nodes(self, x, mask_ratio, test_indices):
        """
        Masks nodes after removing the test nodes
        Input:
          x: Graph object
          mask_ratio: Proportion of genes to be masked
          test_indices: Indices of the test nodes
        Output:
          Masked tensor
        """
        num_nodes = x.size(0)
        mask_size = int(mask_ratio * num_nodes)
        mask_indices = random.sample(range(num_nodes), mask_size)
        # Remove the test indices
        mask_indices = list(set(mask_indices) | set(test_indices))
        # print(mask_size)
        mask_indices = torch.tensor(mask_indices)
        tensor = torch.ones(num_nodes)
        tensor[mask_indices] = 0

        return tensor
