# -*- coding: utf-8 -*-
import argparse
import numpy as np
import torch
import random
import copy
import time
from tqdm import tqdm
from sklearn.cluster import KMeans

from config import scGTNConfig
from model import scGTN
from preprocess import DatasetLoader
from utils import cluster_acc, nmi, ari


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed + 1)
    torch.manual_seed(seed + 2)
    torch.cuda.manual_seed(seed + 3)
    torch.backends.cudnn.deterministic = True


def parse_args():
    parser = argparse.ArgumentParser(description="scGTN Training")

    # Data
    parser.add_argument("--dataset", type=str, default="Muraro_human_Pancreas_cell")
    parser.add_argument("--data_dir", type=str, default="datasets")
    parser.add_argument("--n_top_genes", type=int, default=2000)

    # Model
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_hidden_layers", type=int, default=6)
    parser.add_argument("--num_attention_heads", type=int, default=8)
    parser.add_argument("--intermediate_size", type=int, default=512)

    # Training
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--pretrain_epochs", type=int, default=200)
    parser.add_argument("--finetune_epochs", type=int, default=200)

    # Loss weights
    parser.add_argument("--lambda_otc", type=float, default=10.0)
    parser.add_argument("--lambda_cor", type=float, default=0.7)
    parser.add_argument("--lambda_zinb", type=float, default=1.0)
    parser.add_argument("--lambda_graph", type=float, default=0.5)
    parser.add_argument("--lambda_cor_diag", type=float, default=0.0015)

    # Graph augmentation
    parser.add_argument("--n_neighbors", type=int, default=15)
    parser.add_argument("--edge_drop_rate", type=float, default=0.1)
    parser.add_argument("--ppr_alpha", type=float, default=0.2)
    parser.add_argument("--noise_std", type=float, default=0.1)

    # Other
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    return parser.parse_args()


def get_n_top_genes(dataset_name):
    if 'Mouse_Pancreas_cell' in dataset_name:
        return 1500
    elif 'Human_Pancreas_cell' in dataset_name:
        return 2000  # Human Pancreas 1, 2, 3, Muraro
    elif 'HumanLiver' in dataset_name or 'Human_Liver' in dataset_name:
        return 1500  # Sonya_HumanLiver_counts_top5000
    else:
        return 2000  # Default


def apply_dataset_config(args):
    """Apply dataset-specific hyperparameters"""
    name = args.dataset

    args.n_top_genes = get_n_top_genes(name)

    if name == 'Muraro_human_Pancreas_cell':
        args.lr = 1.3e-5
        args.lambda_otc = 1.5
        args.lambda_cor = 0.75
        args.lambda_zinb = 1.5
        args.lambda_graph = 0.45
        args.hidden_size = 256
        args.num_attention_heads = 2
        args.intermediate_size = 512

    elif name == 'Maayan_Human_Pancreas_cell_1':
        args.lr = 1.1e-3
        args.lambda_otc = 9.9
        args.lambda_cor = 0.37
        args.lambda_zinb = 0.76
        args.lambda_graph = 0.57
        args.hidden_size = 128
        args.num_attention_heads = 2
        args.intermediate_size = 512

    elif name == 'Maayan_Human_Pancreas_cell_2':
        args.lr = 1.6e-3
        args.lambda_otc = 5.6
        args.lambda_cor = 0.88
        args.lambda_zinb = 0.58
        args.lambda_graph = 0.35
        args.hidden_size = 256
        args.num_attention_heads = 8
        args.intermediate_size = 512

    elif name == 'Maayan_Human_Pancreas_cell_3':
        args.lr = 2.1e-4
        args.lambda_otc = 7.0
        args.lambda_cor = 0.64
        args.lambda_zinb = 1.4
        args.lambda_graph = 0.22
        args.hidden_size = 128
        args.num_attention_heads = 4
        args.intermediate_size = 1024

    elif name == 'Sonya_HumanLiver_counts_top5000':
        args.lr = 1.4e-5
        args.lambda_otc = 24.3
        args.lambda_cor = 0.37
        args.lambda_zinb = 0.52
        args.lambda_graph = 0.30
        args.hidden_size = 512
        args.num_attention_heads = 8
        args.intermediate_size = 512

    elif name == 'Grace_CITE_CBMC_counts_top2000':
        args.lr = 1.7e-4
        args.lambda_otc = 13.0
        args.lambda_cor = 1.3
        args.lambda_zinb = 1.2
        args.lambda_graph = 0.80
        args.hidden_size = 128
        args.num_attention_heads = 8
        args.intermediate_size = 1024

    elif name == 'Maayan_Mouse_Pancreas_cell_2':
        args.lr = 2.2e-4
        args.lambda_otc = 22.4
        args.lambda_cor = 0.57
        args.lambda_zinb = 0.84
        args.lambda_graph = 0.15
        args.hidden_size = 128
        args.num_attention_heads = 4
        args.intermediate_size = 1024

    return args


if __name__ == "__main__":
    args = parse_args()
    args = apply_dataset_config(args)
    set_seed(args.seed)

    # Load data
    data_obj = DatasetLoader(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        k=args.n_neighbors,
        edge_drop_rate=args.edge_drop_rate,
        ppr_alpha=args.ppr_alpha,
        noise_std=args.noise_std
    )

    device = torch.device(args.device)
    data = data_obj.load(device=device, n_top_genes=args.n_top_genes)

    nfeature = data['metadata']['n_genes']
    nclass = data['metadata']['n_clusters']

    print(f"Dataset: {args.dataset}")
    print(f"Cells: {data['metadata']['n_cells']}, Genes: {nfeature}, Clusters: {nclass}")

    # Configure model
    config = scGTNConfig(
        x_size=nfeature,
        y_size=nclass,
        k=args.n_neighbors,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        intermediate_size=args.intermediate_size
    )

    # Initialize model
    model = scGTN(config)
    model.data = data
    model = model.to(device)

    # Move data to device
    for key in ['X', 'X2', 'y', 'raw_embeddings', 'raw_embeddings2',
                'int_embeddings', 'hop_embeddings', 'int_embeddings2', 'hop_embeddings2',
                'X_features', 'A', 'A1', 'A2', 'neighbor_indices', 'neighbor_indices2']:
        if key in model.data and isinstance(model.data[key], torch.Tensor):
            model.data[key] = model.data[key].to(device)

    # Initialize cluster centers
    with torch.no_grad():
        z, z2 = model.get_embeddings()
        kmeans = KMeans(n_clusters=nclass, n_init=20, random_state=2021)
        kmeans.fit(z.cpu().numpy())
        model.cluster_layer.data = torch.tensor(kmeans.cluster_centers_, device=device)

    # Training
    t_begin = time.time()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_pretrain = {'acc': 0}
    best_finetune = {'acc': 0}

    # Stage 1: Pre-training
    print("\n[Stage 1] Pre-training...")
    pbar = tqdm(range(args.pretrain_epochs), desc="Pre-train")
    for epoch in pbar:
        model.train()
        optimizer.zero_grad()

        z, z2 = model.forward(
            model.data['raw_embeddings'], model.data['raw_embeddings2'],
            model.data['int_embeddings'], model.data['hop_embeddings'],
            model.data['int_embeddings2'], model.data['hop_embeddings2'],
            x_features=model.data['X_features'],
            adj1=model.data['A1'], adj2=model.data['A2'],
            neighbor_indices=model.data['neighbor_indices'],
            neighbor_indices2=model.data['neighbor_indices2']
        )

        losses = model.compute_losses(z, z2, model.data['X'], model.data['A'],
                                       model.data['A2'], use_otc=False,
                                       lambda_cor=args.lambda_cor_diag)

        loss = (args.lambda_cor * losses['loss_cor'] +
                args.lambda_zinb * losses['loss_zinb'] +
                args.lambda_graph * losses['loss_graph'])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        # Evaluate
        with torch.no_grad():
            alpha = torch.sigmoid(model.fusion_weight).item()
            z_fused = alpha * z + (1 - alpha) * z2

        pred = KMeans(n_clusters=nclass, n_init=5).fit_predict(z_fused.cpu().numpy())
        y_true = model.data['y'].cpu().numpy()
        acc = cluster_acc(pred, y_true)

        if acc > best_pretrain['acc']:
            best_pretrain = {'acc': acc, 'nmi': nmi(pred, y_true), 'ari': ari(pred, y_true),
                            'state': copy.deepcopy(model.state_dict())}

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    # Load best pre-training model
    if best_pretrain.get('state'):
        model.load_state_dict(best_pretrain['state'])

    print(f"Pre-train best: ACC={best_pretrain['acc']:.4f}, NMI={best_pretrain['nmi']:.4f}, ARI={best_pretrain['ari']:.4f}")

    # Re-initialize cluster centers
    with torch.no_grad():
        z, z2 = model.get_embeddings()
        alpha = torch.sigmoid(model.fusion_weight).item()
        z_fused = alpha * z + (1 - alpha) * z2
        kmeans = KMeans(n_clusters=nclass, n_init=20, random_state=2021)
        y_pred = kmeans.fit_predict(z_fused.cpu().numpy())
        model.cluster_layer.data = torch.tensor(kmeans.cluster_centers_, device=device)

    target_distribution = None

    # Stage 2: Fine-tuning with OTC
    print("\n[Stage 2] Fine-tuning...")
    pbar = tqdm(range(args.finetune_epochs), desc="Fine-tune")
    for epoch in pbar:
        model.train()
        optimizer.zero_grad()

        z, z2 = model.forward(
            model.data['raw_embeddings'], model.data['raw_embeddings2'],
            model.data['int_embeddings'], model.data['hop_embeddings'],
            model.data['int_embeddings2'], model.data['hop_embeddings2'],
            x_features=model.data['X_features'],
            adj1=model.data['A1'], adj2=model.data['A2'],
            neighbor_indices=model.data['neighbor_indices'],
            neighbor_indices2=model.data['neighbor_indices2']
        )

        losses = model.compute_losses(z, z2, model.data['X'], model.data['A'],
                                       model.data['A2'], use_otc=True,
                                       lambda_cor=args.lambda_cor_diag,
                                       target_distribution=target_distribution)

        loss = (args.lambda_otc * losses['loss_otc'] +
                args.lambda_cor * losses['loss_cor'] +
                args.lambda_zinb * losses['loss_zinb'] +
                args.lambda_graph * losses['loss_graph'])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        # Evaluate
        with torch.no_grad():
            alpha = torch.sigmoid(model.fusion_weight).item()
            z_fused = alpha * z + (1 - alpha) * z2

        pred = KMeans(n_clusters=nclass, n_init=5).fit_predict(z_fused.cpu().numpy())
        y_true = model.data['y'].cpu().numpy()
        acc = cluster_acc(pred, y_true)

        if acc > best_finetune['acc']:
            best_finetune = {'acc': acc, 'nmi': nmi(pred, y_true), 'ari': ari(pred, y_true)}

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    t_end = time.time()

    # Results
    print("\n" + "="*50)
    print("Final Results")
    print("="*50)
    print(f"Pre-training - ACC: {best_pretrain['acc']:.4f}, NMI: {best_pretrain['nmi']:.4f}, ARI: {best_pretrain['ari']:.4f}")
    print(f"Fine-tuning  - ACC: {best_finetune['acc']:.4f}, NMI: {best_finetune['nmi']:.4f}, ARI: {best_finetune['ari']:.4f}")
    print(f"Total time: {t_end - t_begin:.2f}s")
