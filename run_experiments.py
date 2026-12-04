import copy
import os
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.transforms as T
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from torch_geometric.data import Data
from torch_geometric.nn import RGCNConv
from torch_geometric.utils import negative_sampling

# ---------------------------------------------------------
# CONFIGURATION 
# ---------------------------------------------------------
BASE_DIR = os.getenv("GRAPH_SSL_BASE_DIR", ".")
GRAPH_PATH = os.path.join(BASE_DIR, "graph_with_confidence_scores.graphml")
RESULTS_DIR = os.path.join(BASE_DIR, "Results")
os.makedirs(RESULTS_DIR, exist_ok=True)

UMLS_API_KEY = os.getenv("UMLS_API_KEY", "")
PUBMED_EMAIL = os.getenv("PUBMED_EMAIL", "researcher@example.org")

SEEDS = [42, 123, 456, 789, 2024]
PRIMARY_SEED = 42
MAX_EPOCHS = 100
NODE_EMB_DIM = 32
HIDDEN_DIM = 128

REL_KEY = "predicate"
TARGET_CUI = "C0242379"
TARGET_DISEASE_NAME = "Malignant neoplasm of lung"
TARGET_PUBMED_QUERY = "(lung cancer OR lung neoplasm OR pulmonary carcinoma OR bronchial cancer)"
STRICT_DRUG_TYPES = ["phsu", "antb", "chvp", "clin", "horm"]

NON_DRUG_KEYWORDS = [
    "cell", "blood", "urine", "saliva", "fat", "milk", "venom", "coal",
    "oxygen", "water", "paraffin", "acid", "solution", "buffer", "oil", "dialysis", "gel",
    "gene", "allele", "cdna", "protein", "receptor", "antibody", "immunoglobulin", "complex",
    "serum", "tissue", "extract", "media", "air", "element", "carbohydrate",
    "organic solvent", "structure", "chylomicron", "hemoglobin", "albumin", "cytokine",
    "histone", "genome", "matrix", "leukocyte", "interleukin", "interferon",
    "vaccine", "sugar", "fructose", "starch", "sucrose", "lecithin", "copper", "cesium",
    "chloride", "saline", "dextrose", "adjuvant", "propolis", "contraceptive", "progestin",
    "acetone", "dipyridamole", "diagnostic", "contrast media",
]

NIH_RAW_DATA = """
Abraxane (Paclitaxel Albumin-stabilized Nanoparticle Formulation)
Adagrasib
Afatinib Dimaleate
Afinitor (Everolimus)
Afinitor Disperz (Everolimus)
Alecensa (Alectinib)
Alectinib
Alimta (Pemetrexed Disodium)
Alunbrig (Brigatinib)
Alymsys (Bevacizumab)
Amivantamab-vmjw
Atezolizumab
Atezolizumab and Hyaluronidase-tqjs
Augtyro (Repotrectinib)
Avastin (Bevacizumab)
Bevacizumab
Binimetinib
Bizengri (Zenocutuzumab-zbco)
Braftovi (Encorafenib)
Brigatinib
Capmatinib Hydrochloride
Cemiplimab-rwlc
Ceritinib
Crizotinib
Cyramza (Ramucirumab)
Dabrafenib Mesylate
Dacomitinib
Docetaxel
Doxorubicin Hydrochloride
Durvalumab
Encorafenib
Enhertu (Fam-Trastuzumab Deruxtecan-nxki)
Ensacove (Ensartinib Hydrochloride)
Ensartinib Hydrochloride
Entrectinib
Erlotinib Hydrochloride
Everolimus
Fam-Trastuzumab Deruxtecan-nxki
Gavreto (Pralsetinib)
Gefitinib
Gilotrif (Afatinib Dimaleate)
Gemcitabine Hydrochloride
Gemzar (Gemcitabine Hydrochloride)
Imfinzi (Durvalumab)
Imjudo (Tremelimumab-actl)
Infugem (Gemcitabine Hydrochloride)
Ipilimumab
Iressa (Gefitinib)
Keytruda (Pembrolizumab)
Krazati (Adagrasib)
Lazcluze (Lazertinib Mesylate Hydrate)
Lazertinib Mesylate Hydrate
Libtayo (Cemiplimab-rwlc)
Lorbrena (Lorlatinib)
Lorlatinib
Lumakras (Sotorasib)
Mekinist (Trametinib Dimethyl Sulfoxide)
Mektovi (Binimetinib)
Methotrexate Sodium
Mvasi (Bevacizumab)
Necitumumab
Nivolumab
Nivolumab and Hyaluronidase-nvhy
Opdivo (Nivolumab)
Opdivo Qvantig (Nivolumab and Hyaluronidase-nvhy)
Osimertinib Mesylate
Paclitaxel
Paclitaxel Albumin-stabilized Nanoparticle Formulation
Pembrolizumab
Pemetrexed Disodium
Portrazza (Necitumumab)
Pralsetinib
Ramucirumab
Repotrectinib
Retevmo (Selpercatinib)
Rozlytrek (Entrectinib)
Rybrevant (Amivantamab-vmjw)
Selpercatinib
Sotorasib
Tabrecta (Capmatinib Hydrochloride)
Tafinlar (Dabrafenib Mesylate)
Tagrisso (Osimertinib Mesylate)
Tarceva (Erlotinib Hydrochloride)
Taxotere (Docetaxel)
Tecentriq (Atezolizumab)
Tecentriq Hybreza (Atezolizumab and Hyaluronidase-tqjs)
Tepmetko (Tepotinib Hydrochloride)
Tepotinib Hydrochloride
Trametinib Dimethyl Sulfoxide
Tremelimumab-actl
Vizimpro (Dacomitinib)
Vinorelbine Tartrate
Xalkori (Crizotinib)
Yervoy (Ipilimumab)
Zenocutuzumab-zbco
Zirabev (Bevacizumab)
Zykadia (Ceritinib)
CARBOPLATIN-TAXOL
GEMCITABINE-CISPLATIN
Etopophos (Etoposide Phosphate)
Etoposide
Etoposide Phosphate
Hycamtin (Topotecan Hydrochloride)
Imdelltra (Tarlatamab-dlle)
Lurbinectedin
Tarlatamab-dlle
Topotecan Hydrochloride
Zepzelca (Lurbinectedin)
"""

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_nih_drug_set(raw_text: str) -> set[str]:
    cleaned = set()
    for line in raw_text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        match = re.match(r"^(.*?)(?:\((.*?)\))?$", line)
        if not match:
            continue
        brand = match.group(1).strip().lower()
        generic = match.group(2).strip().lower() if match.group(2) else ""
        for term in (brand, generic):
            if term:
                cleaned.add(term)
                base_word = term.split()[0].replace("-", " ").split()[0]
                if len(base_word) > 4:
                    cleaned.add(base_word)
    return cleaned


NIH_DRUGS_CLEAN = build_nih_drug_set(NIH_RAW_DATA)


def check_nih_status(name: str) -> str:
    name_clean = str(name).lower().strip()
    if name_clean in NIH_DRUGS_CLEAN:
        return "Verified"
    for drug in NIH_DRUGS_CLEAN:
        if len(drug) > 4 and (drug in name_clean or name_clean in drug):
            return "Verified"
    return "No Match"


def is_valid_clinical_drug(name: str) -> bool:
    name_clean = str(name).lower().strip()
    if any(kw in name_clean for kw in NON_DRUG_KEYWORDS):
        return False
    if len(name_clean) < 3 or name_clean.startswith("c0") or name_clean.isdigit():
        return False
    return True


def get_umls_name(cui: str, api_key: str) -> str:
    if not api_key:
        return cui
    url = f"https://uts-ws.nlm.nih.gov/rest/content/current/CUI/{cui}"
    try:
        resp = requests.get(url, params={"apiKey": api_key}, timeout=8)
        if resp.status_code == 200:
            return resp.json()["result"]["name"]
    except Exception:
        pass
    return cui


def check_pubmed_count(term1: str, term2: str, email: str) -> int:
    if not term1 or not term2 or term1.startswith("C0"):
        return 0
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    query = f'("{term1}") AND ({term2})'
    try:
        resp = requests.get(
            url,
            params={"db": "pubmed", "term": query, "retmode": "xml", "email": email},
            timeout=8,
        )
        return int(ET.fromstring(resp.content).find("Count").text)
    except Exception:
        return 0


# ---------------------------------------------------------
# GRAPH LOADING & SPLIT
# ---------------------------------------------------------
def load_graph_and_splits(graph_path: str, split_seed: int = PRIMARY_SEED):
    g_raw = nx.read_graphml(graph_path)
    id2cui, cui2id, node_types = {}, {}, {}
    for idx, (node_id, data_node) in enumerate(g_raw.nodes(data=True)):
        id2cui[idx] = node_id
        cui2id[node_id] = idx
        node_types[idx] = data_node.get("semtype", "unknown").lower()

    g_relabeled = nx.relabel_nodes(g_raw, cui2id)
    num_nodes = len(node_types)

    relations = sorted({d[REL_KEY] for _, _, d in g_relabeled.edges(data=True)})
    rel2id = {rel: idx for idx, rel in enumerate(relations)}
    num_relations = len(rel2id)

    nodes_list = list(g_relabeled.nodes())
    id_map = {n: idx for idx, n in enumerate(nodes_list)}

    edge_index_list, edge_type_list, edge_conf_list = [], [], []
    for u, v, d in g_relabeled.edges(data=True):
        edge_index_list.append([id_map[u], id_map[v]])
        edge_type_list.append(rel2id[d[REL_KEY]])
        edge_conf_list.append(d.get("confidence", 1.0))

    semtype_array = [[node_types[i]] for i in range(num_nodes)]
    x_features = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit_transform(semtype_array)

    full_data = Data(
        x=torch.tensor(x_features, dtype=torch.float),
        edge_index=torch.tensor(edge_index_list, dtype=torch.long).t().contiguous(),
        edge_type=torch.tensor(edge_type_list, dtype=torch.long),
        edge_confidence=torch.tensor(edge_conf_list, dtype=torch.float),
    )

    set_seed(split_seed)
    splitter = T.RandomLinkSplit(
        num_val=0.15,
        num_test=0.15,
        is_undirected=False,
        add_negative_train_samples=True,
        disjoint_train_ratio=0.2,
        key="edge_label",
    )
    train_data, val_data, test_data = splitter(full_data)

    rel_counts = Counter(edge_type_list)
    weights = torch.tensor([1.0 / (rel_counts[i] + 1) for i in range(num_relations)], dtype=torch.float)
    weights = (weights / weights.mean()).to(device)

    return (
        g_relabeled,
        id2cui,
        cui2id,
        node_types,
        full_data,
        train_data,
        val_data,
        test_data,
        weights,
        num_nodes,
        full_data.x.size(1),
        num_relations,
    )


# ---------------------------------------------------------
# MODELS & EVALUATION
# ---------------------------------------------------------
class RGCNEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_rel: int):
        super().__init__()
        self.conv1 = RGCNConv(in_dim, hidden_dim, num_rel)
        self.conv2 = RGCNConv(hidden_dim, hidden_dim, num_rel)

    def forward(self, x, edge_index, edge_type):
        x = F.relu(self.conv1(x, edge_index, edge_type))
        return self.conv2(x, edge_index, edge_type)


class GraphJEPA(nn.Module):
    def __init__(self, num_nodes: int, node_emb_dim: int, sem_in_dim: int, hidden_dim: int, num_rel: int):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, node_emb_dim)
        in_dim = sem_in_dim + node_emb_dim
        self.ctx = RGCNEncoder(in_dim, hidden_dim, num_rel)
        self.tgt = RGCNEncoder(in_dim, hidden_dim, num_rel)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.rel_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_rel)
        )
        self.tgt.load_state_dict(self.ctx.state_dict())
        for p in self.tgt.parameters():
            p.requires_grad = False

    def get_features(self, x):
        node_ids = torch.arange(x.size(0), device=x.device)
        return torch.cat([x, self.node_emb(node_ids)], dim=-1)

    def forward_jepa(self, x, full_ei, full_et, mask_ei, mask_et):
        xc = self.get_features(x)
        z_ctx = self.ctx(xc, mask_ei, mask_et)
        pred_z = self.predictor(z_ctx)
        with torch.no_grad():
            z_tgt = self.tgt(xc, full_ei, full_et)
        return pred_z, z_tgt, z_ctx

    def predict_relation(self, z, edge_index):
        return self.rel_head(torch.cat([z[edge_index[0]], z[edge_index[1]]], dim=-1))


class DINOHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 768, hidden_dim: int = 512, bottleneck_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        self.last_layer = nn.utils.weight_norm(nn.Linear(bottleneck_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1.0)
        self.last_layer.weight_g.requires_grad = False

    def forward(self, x):
        return self.last_layer(F.normalize(self.mlp(x), dim=-1, p=2))


class GraphDINOv2(nn.Module):
    def __init__(self, num_nodes: int, node_emb_dim: int, sem_in_dim: int, hidden_dim: int, num_rel: int, num_prototypes: int = 768):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, node_emb_dim)
        in_dim = sem_in_dim + node_emb_dim
        self.student_backbone = RGCNEncoder(in_dim, hidden_dim, num_rel)
        self.teacher_backbone = RGCNEncoder(in_dim, hidden_dim, num_rel)
        self.student_head = DINOHead(hidden_dim, out_dim=num_prototypes)
        self.teacher_head = DINOHead(hidden_dim, out_dim=num_prototypes)
        self.rel_head = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_rel))
        self.teacher_backbone.load_state_dict(self.student_backbone.state_dict())
        self.teacher_head.load_state_dict(self.student_head.state_dict())
        for p in list(self.teacher_backbone.parameters()) + list(self.teacher_head.parameters()):
            p.requires_grad = False

    def get_features(self, x):
        return torch.cat([x, self.node_emb(torch.arange(x.size(0), device=x.device))], dim=-1)

    def predict_relation(self, z, edge_index):
        return self.rel_head(torch.cat([z[edge_index[0]], z[edge_index[1]]], dim=-1))


class GraphBarlowTwins(nn.Module):
    def __init__(self, num_nodes: int, node_emb_dim: int, sem_in_dim: int, hidden_dim: int, num_rel: int, proj_dim: int = 512):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, node_emb_dim)
        self.encoder = RGCNEncoder(sem_in_dim + node_emb_dim, hidden_dim, num_rel)
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim), nn.BatchNorm1d(proj_dim), nn.ReLU(),
            nn.Linear(proj_dim, proj_dim), nn.BatchNorm1d(proj_dim), nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.rel_head = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_rel))

    def get_features(self, x):
        return torch.cat([x, self.node_emb(torch.arange(x.size(0), device=x.device))], dim=-1)

    def forward(self, x, ei, et):
        h = self.encoder(self.get_features(x), ei, et)
        return h, self.projector(h)

    def predict_relation(self, h, edge_index):
        return self.rel_head(torch.cat([h[edge_index[0]], h[edge_index[1]]], dim=-1))


class GraphSimCLR(nn.Module):
    def __init__(self, num_nodes: int, node_emb_dim: int, sem_in_dim: int, hidden_dim: int, num_rel: int, proj_dim: int = 128):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, node_emb_dim)
        self.encoder = RGCNEncoder(sem_in_dim + node_emb_dim, hidden_dim, num_rel)
        self.proj_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, proj_dim))
        self.rel_head = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_rel))

    def get_features(self, x):
        return torch.cat([x, self.node_emb(torch.arange(x.size(0), device=x.device))], dim=-1)

    def forward(self, x, ei, et):
        h = self.encoder(self.get_features(x), ei, et)
        return h, F.normalize(self.proj_head(h), dim=-1, p=2)

    def predict_relation(self, h, edge_index):
        return self.rel_head(torch.cat([h[edge_index[0]], h[edge_index[1]]], dim=-1))


class GraphSimSiam(nn.Module):
    def __init__(self, num_nodes: int, node_emb_dim: int, sem_in_dim: int, hidden_dim: int, num_rel: int, proj_dim: int = 256):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, node_emb_dim)
        self.encoder = RGCNEncoder(sem_in_dim + node_emb_dim, hidden_dim, num_rel)
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim, bias=False), nn.BatchNorm1d(proj_dim), nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim, bias=False), nn.BatchNorm1d(proj_dim), nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim, bias=False), nn.BatchNorm1d(proj_dim, affine=False),
        )
        b_dim = proj_dim // 4
        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, b_dim, bias=False), nn.BatchNorm1d(b_dim), nn.ReLU(inplace=True),
            nn.Linear(b_dim, proj_dim),
        )
        self.rel_head = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_rel))

    def get_features(self, x):
        return torch.cat([x, self.node_emb(torch.arange(x.size(0), device=x.device))], dim=-1)

    def forward(self, x, ei, et):
        h = self.encoder(self.get_features(x), ei, et)
        z = self.projector(h)
        return h, z, self.predictor(z)

    def predict_relation(self, h, edge_index):
        return self.rel_head(torch.cat([h[edge_index[0]], h[edge_index[1]]], dim=-1))


class GraphBYOL(nn.Module):
    def __init__(self, num_nodes: int, node_emb_dim: int, sem_in_dim: int, hidden_dim: int, num_rel: int, proj_dim: int = 256, ema_decay: float = 0.99):
        super().__init__()
        self.ema_decay = ema_decay
        self.node_emb = nn.Embedding(num_nodes, node_emb_dim)
        self.online_encoder = RGCNEncoder(sem_in_dim + node_emb_dim, hidden_dim, num_rel)
        self.online_projector = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim), nn.BatchNorm1d(proj_dim), nn.ReLU(), nn.Linear(proj_dim, proj_dim)
        )
        self.online_predictor = nn.Sequential(
            nn.Linear(proj_dim, proj_dim), nn.BatchNorm1d(proj_dim), nn.ReLU(), nn.Linear(proj_dim, proj_dim)
        )
        self.target_encoder = copy.deepcopy(self.online_encoder)
        self.target_projector = copy.deepcopy(self.online_projector)
        for p in list(self.target_encoder.parameters()) + list(self.target_projector.parameters()):
            p.requires_grad = False
        self.rel_head = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_rel))

    def get_features(self, x):
        return torch.cat([x, self.node_emb(torch.arange(x.size(0), device=x.device))], dim=-1)

    @torch.no_grad()
    def update_target(self):
        for o, t in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            t.data = self.ema_decay * t.data + (1.0 - self.ema_decay) * o.data
        for o, t in zip(self.online_projector.parameters(), self.target_projector.parameters()):
            t.data = self.ema_decay * t.data + (1.0 - self.ema_decay) * o.data

    def predict_relation(self, h, edge_index):
        return self.rel_head(torch.cat([h[edge_index[0]], h[edge_index[1]]], dim=-1))


class GraphVICReg(nn.Module):
    def __init__(self, num_nodes: int, node_emb_dim: int, sem_in_dim: int, hidden_dim: int, num_rel: int, proj_dim: int = 512):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, node_emb_dim)
        self.encoder = RGCNEncoder(sem_in_dim + node_emb_dim, hidden_dim, num_rel)
        self.expander = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim), nn.BatchNorm1d(proj_dim), nn.ReLU(),
            nn.Linear(proj_dim, proj_dim), nn.BatchNorm1d(proj_dim), nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.rel_head = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_rel))

    def get_features(self, x):
        return torch.cat([x, self.node_emb(torch.arange(x.size(0), device=x.device))], dim=-1)

    def forward(self, x, ei, et):
        h = self.encoder(self.get_features(x), ei, et)
        return h, self.expander(h)

    def predict_relation(self, h, edge_index):
        return self.rel_head(torch.cat([h[edge_index[0]], h[edge_index[1]]], dim=-1))


@torch.no_grad()
def evaluate_model(model, eval_data, get_embeddings_fn, threshold=None):
    model.eval()
    eval_data = eval_data.to(device)
    z = get_embeddings_fn(model, eval_data)
    logits = model.predict_relation(z, eval_data.edge_label_index)
    scores = torch.softmax(logits, dim=-1).max(dim=-1)[0].cpu().numpy()
    labels = eval_data.edge_label.cpu().numpy()

    roc_auc = roc_auc_score(labels, scores)
    if threshold is None:
        grid = np.linspace(0.30, 0.70, 41)
        f1s = [f1_score(labels, (scores >= th).astype(int), zero_division=0) for th in grid]
        opt_th = float(grid[int(np.argmax(f1s))])
    else:
        opt_th = float(threshold)

    preds = (scores >= opt_th).astype(int)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, zero_division=0)
    return roc_auc, acc, f1, opt_th


def run_jepa(seed, use_adamw, clip_grad, mask_ratio, patience, joint_ckpt, train_data, val_data, test_data, rel_weights, num_nodes, sem_in_dim, num_relations):
    set_seed(seed)
    model = GraphJEPA(num_nodes, NODE_EMB_DIM, sem_in_dim, HIDDEN_DIM, num_relations).to(device)
    optimizer = (
        torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        if use_adamw
        else torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
    )
    get_emb = lambda m, d: m.ctx(m.get_features(d.x), d.edge_index, d.edge_type)
    best_score, best_state, best_th, wait = -1.0, None, 0.50, 0
    td = train_data.to(device)
    num_edges = td.edge_index.size(1)

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        keep = torch.rand(num_edges, device=device) > mask_ratio
        pred_z, z_tgt, z_ctx = model.forward_jepa(
            td.x, td.edge_index, td.edge_type, td.edge_index[:, keep], td.edge_type[keep]
        )
        loss_jepa = F.mse_loss(pred_z, z_tgt)
        loss_var = torch.mean(F.relu(1.0 - torch.sqrt(z_ctx.var(dim=0) + 1e-4)))
        logits = model.predict_relation(z_ctx, td.edge_index)
        loss_rel = (td.edge_confidence * F.cross_entropy(logits, td.edge_type, weight=rel_weights, reduction="none")).mean()
        neg_edges = negative_sampling(td.edge_index, num_nodes=td.x.size(0), num_neg_samples=num_edges // 2)
        neg_logits = model.predict_relation(z_ctx, neg_edges)
        loss_neg = F.binary_cross_entropy_with_logits(neg_logits.max(dim=-1)[0], torch.zeros(neg_edges.size(1), device=device))

        loss = loss_jepa + 1.2 * loss_rel + 0.5 * loss_neg + 1.0 * loss_var
        optimizer.zero_grad()
        loss.backward()
        if clip_grad:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
        optimizer.step()
        for pt, pc in zip(model.tgt.parameters(), model.ctx.parameters()):
            pt.data = 0.99 * pt.data + 0.01 * pc.data

        if epoch % 2 == 0:
            v_auc, _, v_f1, v_th = evaluate_model(model, val_data, get_emb, threshold=None)
            score = (v_auc + v_f1) / 2.0 if joint_ckpt else v_auc
            if score > best_score:
                best_score, best_th, wait = score, v_th, 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    res_fixed = evaluate_model(model, test_data, get_emb, threshold=0.50)
    res_cal = evaluate_model(model, test_data, get_emb, threshold=best_th)
    return model, res_fixed, res_cal


def run_comparator(model_name, seed, train_data, val_data, test_data, rel_weights, num_nodes, sem_in_dim, num_relations):
    set_seed(seed)
    td = train_data.to(device)
    num_edges = td.edge_index.size(1)

    if model_name == "DINOv2":
        model = GraphDINOv2(num_nodes, NODE_EMB_DIM, sem_in_dim, HIDDEN_DIM, num_relations, 768).to(device)
        center = torch.zeros(1, 768, device=device)
        get_emb = lambda m, d: m.student_backbone(m.get_features(d.x), d.edge_index, d.edge_type)
    elif model_name == "Barlow Twins":
        model = GraphBarlowTwins(num_nodes, NODE_EMB_DIM, sem_in_dim, HIDDEN_DIM, num_relations, 512).to(device)
        get_emb = lambda m, d: m.encoder(m.get_features(d.x), d.edge_index, d.edge_type)
    elif model_name == "SimCLR":
        model = GraphSimCLR(num_nodes, NODE_EMB_DIM, sem_in_dim, HIDDEN_DIM, num_relations, 128).to(device)
        get_emb = lambda m, d: m.encoder(m.get_features(d.x), d.edge_index, d.edge_type)
    elif model_name == "SimSiam":
        model = GraphSimSiam(num_nodes, NODE_EMB_DIM, sem_in_dim, HIDDEN_DIM, num_relations, 256).to(device)
        get_emb = lambda m, d: m.encoder(m.get_features(d.x), d.edge_index, d.edge_type)
    elif model_name == "BYOL":
        model = GraphBYOL(num_nodes, NODE_EMB_DIM, sem_in_dim, HIDDEN_DIM, num_relations, 256).to(device)
        get_emb = lambda m, d: m.online_encoder(m.get_features(d.x), d.edge_index, d.edge_type)
    elif model_name == "VICReg":
        model = GraphVICReg(num_nodes, NODE_EMB_DIM, sem_in_dim, HIDDEN_DIM, num_relations, 512).to(device)
        get_emb = lambda m, d: m.encoder(m.get_features(d.x), d.edge_index, d.edge_type)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    best_score, best_state, best_th, wait = -1.0, None, 0.50, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        if model_name == "DINOv2":
            t_temp = 0.04 + (0.07 - 0.04) * min(epoch, 30) / 30.0
            m1 = torch.rand(num_edges, device=device) > 0.25
            m2 = torch.rand(num_edges, device=device) > 0.125
            xc = model.get_features(td.x)
            z_s = model.student_backbone(xc, td.edge_index[:, m1], td.edge_type[m1])
            s_out = model.student_head(z_s)
            with torch.no_grad():
                t_out = model.teacher_head(model.teacher_backbone(xc, td.edge_index[:, m2], td.edge_type[m2]))
            t_probs = F.softmax((t_out - center) / t_temp, dim=-1).detach()
            loss_ssl = torch.sum(-t_probs * F.log_softmax(s_out / 0.1, dim=-1), dim=-1).mean()
            center = 0.9 * center + 0.1 * t_out.mean(dim=0, keepdim=True)
            idx = torch.randperm(z_s.size(0), device=device)[:1024]
            zn = F.normalize(z_s[idx], p=2, dim=-1)
            dist = torch.cdist(zn, zn, p=2) + torch.eye(zn.size(0), device=device) * 1e5
            loss_koleo = -torch.mean(torch.log(dist.min(dim=-1)[0] + 1e-8))
            logits = model.predict_relation(z_s, td.edge_index)
            loss_rel = (td.edge_confidence * F.cross_entropy(logits, td.edge_type, weight=rel_weights, reduction="none")).mean()
            loss = loss_ssl + 0.1 * loss_koleo + 1.2 * loss_rel
        else:
            drop = 0.25 if model_name == "SimCLR" else 0.20
            m1 = torch.rand(num_edges, device=device) > drop
            m2 = torch.rand(num_edges, device=device) > drop
            ei1, et1 = td.edge_index[:, m1], td.edge_type[m1]
            ei2, et2 = td.edge_index[:, m2], td.edge_type[m2]

            if model_name == "Barlow Twins":
                h1, z1 = model(td.x, ei1, et1)
                _, z2 = model(td.x, ei2, et2)
                z1n = (z1 - z1.mean(0)) / (z1.std(0) + 1e-4)
                z2n = (z2 - z2.mean(0)) / (z2.std(0) + 1e-4)
                c = torch.mm(z1n.t(), z2n) / z1.size(0)
                c_diff = (c - torch.eye(z1.size(1), device=device)).pow(2)
                c_diff[~torch.eye(z1.size(1), dtype=torch.bool, device=device)] *= 5e-3
                loss_ssl = c_diff.sum()
            elif model_name == "SimCLR":
                h1, z1 = model(td.x, ei1, et1)
                _, z2 = model(td.x, ei2, et2)
                idx = torch.randperm(z1.size(0), device=device)[:1024]
                reps = torch.cat([z1[idx], z2[idx]], dim=0)
                sim = torch.matmul(reps, reps.T) / 0.1
                sim.masked_fill_(torch.eye(2 * idx.size(0), dtype=torch.bool, device=device), -9e15)
                lbl = torch.cat([torch.arange(idx.size(0), device=device) + idx.size(0), torch.arange(idx.size(0), device=device)])
                loss_ssl = F.cross_entropy(sim, lbl)
            elif model_name == "SimSiam":
                h1, z1, p1 = model(td.x, ei1, et1)
                _, z2, p2 = model(td.x, ei2, et2)
                d1 = -(F.normalize(p1, dim=-1) * F.normalize(z2.detach(), dim=-1)).sum(dim=-1).mean()
                d2 = -(F.normalize(p2, dim=-1) * F.normalize(z1.detach(), dim=-1)).sum(dim=-1).mean()
                loss_ssl = 0.5 * (d1 + d2)
            elif model_name == "BYOL":
                xc = model.get_features(td.x)
                h1 = model.online_encoder(xc, ei1, et1)
                p1 = model.online_predictor(model.online_projector(h1))
                p2 = model.online_predictor(model.online_projector(model.online_encoder(xc, ei2, et2)))
                with torch.no_grad():
                    zt1 = model.target_projector(model.target_encoder(xc, ei1, et1)).detach()
                    zt2 = model.target_projector(model.target_encoder(xc, ei2, et2)).detach()
                l1 = 2.0 - 2.0 * (F.normalize(p1, dim=-1) * F.normalize(zt2, dim=-1)).sum(dim=-1).mean()
                l2 = 2.0 - 2.0 * (F.normalize(p2, dim=-1) * F.normalize(zt1, dim=-1)).sum(dim=-1).mean()
                loss_ssl = l1 + l2
            elif model_name == "VICReg":
                h1, z1 = model(td.x, ei1, et1)
                _, z2 = model(td.x, ei2, et2)
                sim_l = F.mse_loss(z1, z2)
                std_l = F.relu(1.0 - torch.sqrt(z1.var(0) + 1e-4)).mean() + F.relu(1.0 - torch.sqrt(z2.var(0) + 1e-4)).mean()
                z1c, z2c = z1 - z1.mean(0), z2 - z2.mean(0)
                D = z1.size(1)
                off = ~torch.eye(D, dtype=torch.bool, device=device)
                cov_l = ((z1c.t() @ z1c) / (z1.size(0) - 1))[off].pow(2).sum() / D + ((z2c.t() @ z2c) / (z2.size(0) - 1))[off].pow(2).sum() / D
                loss_ssl = (10.0 * sim_l + 10.0 * std_l + 1.0 * cov_l) * 0.05

            logits = model.predict_relation(h1, td.edge_index)
            loss_rel = (td.edge_confidence * F.cross_entropy(logits, td.edge_type, weight=rel_weights, reduction="none")).mean()
            if model_name == "SimCLR":
                loss = loss_ssl + 1.2 * loss_rel
            else:
                neg_edges = negative_sampling(td.edge_index, num_nodes=td.x.size(0), num_neg_samples=num_edges // 2)
                neg_logits = model.predict_relation(h1, neg_edges)
                loss_neg = F.binary_cross_entropy_with_logits(neg_logits.max(dim=-1)[0], torch.zeros(neg_edges.size(1), device=device))
                loss = loss_ssl + 1.2 * loss_rel + 0.5 * loss_neg

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
        optimizer.step()

        if model_name == "DINOv2":
            for pt, ps in zip(model.teacher_backbone.parameters(), model.student_backbone.parameters()):
                pt.data = 0.992 * pt.data + 0.008 * ps.data
            for pt, ps in zip(model.teacher_head.parameters(), model.student_head.parameters()):
                pt.data = 0.992 * pt.data + 0.008 * ps.data
        elif model_name == "BYOL":
            model.update_target()

        if epoch % 2 == 0:
            v_auc, _, v_f1, v_th = evaluate_model(model, val_data, get_emb, threshold=None)
            score = (v_auc + v_f1) / 2.0
            if score > best_score:
                best_score, best_th, wait = score, v_th, 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= 14:
                    break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    res_cal = evaluate_model(model, test_data, get_emb, threshold=best_th)
    return model, res_cal


# ---------------------------------------------------------
# LUNG CARCINOMA CASE STUDY 
# ---------------------------------------------------------
@torch.no_grad()
def run_lung_case_study(model_label, model, get_full_emb_fn, g_relabeled, id2cui, cui2id, node_types, full_data):
    target_node = cui2id.get(TARGET_CUI)
    if target_node is None:
        raise ValueError(f"Target CUI {TARGET_CUI} not found in graph.")

    model.eval()
    fd = full_data.to(device)
    z = get_full_emb_fn(model, fd)
    g_un = g_relabeled.to_undirected()
    target_z = z[target_node].unsqueeze(0)

    candidate_nodes = []
    for n_id, semtype in node_types.items():
        if n_id == target_node:
            continue
        types_split = [st.strip().lower() for st in str(semtype).split(",")]
        if any(dt in types_split for dt in STRICT_DRUG_TYPES):
            candidate_nodes.append(n_id)

    scored = []
    for u in candidate_nodes:
        cos_sim = F.cosine_similarity(z[u].unsqueeze(0), target_z).item()
        scored.append((u, (cos_sim + 1.0) / 2.0))
    scored.sort(key=lambda item: item[1], reverse=True)

    raw_rows = []
    for u, score in scored:
        try:
            hop = nx.shortest_path_length(g_un, u, target_node)
        except Exception:
            hop = 99
        if 1 <= hop <= 14:
            raw_rows.append({
                "Source_CUI": id2cui[u],
                "Source_Type": node_types[u].upper(),
                "Model_Score": round(score, 6),
                "Distance_Hop": hop,
                "Target_CUI": TARGET_CUI,
                "Target_Name": TARGET_DISEASE_NAME,
            })

    df_raw = pd.DataFrame(raw_rows)
    tertile_limit = len(df_raw) // 3
    resolved_rows = []
    valid_count = 0

    for _, row in df_raw.iterrows():
        cui = row["Source_CUI"]
        if valid_count < tertile_limit:
            name = get_umls_name(cui, UMLS_API_KEY)
            if not is_valid_clinical_drug(name):
                continue
            nih_status = check_nih_status(name)
            pubmed_hits = check_pubmed_count(name, TARGET_PUBMED_QUERY, PUBMED_EMAIL) if nih_status == "Verified" else 0
            valid_count += 1
            time.sleep(0.04)
        else:
            name = cui
            nih_status = "Not Queried"
            pubmed_hits = 0

        resolved_rows.append({
            **row.to_dict(),
            "Source_Name": name,
            "NIH_Status": nih_status,
            "PubMed_Count": pubmed_hits,
        })

    df = pd.DataFrame(resolved_rows)
    mu = df["Model_Score"].mean()
    sigma = df["Model_Score"].std() + 1e-8
    z_scores = (df["Model_Score"] - mu) / sigma
    norm_scores = 1.0 / (1.0 + np.exp(-1.2 * z_scores))
    df["Normalized_Score"] = (norm_scores - norm_scores.min()) / (norm_scores.max() - norm_scores.min() + 1e-8)

    window = df.head(tertile_limit).copy()
    kmeans = KMeans(n_clusters=4, random_state=PRIMARY_SEED, n_init=10)
    window["Cluster"] = kmeans.fit_predict(window[["Normalized_Score"]])
    order = np.argsort(kmeans.cluster_centers_.flatten())
    vh_th = window[window["Cluster"] == order[3]]["Normalized_Score"].min()
    hi_th = window[window["Cluster"] == order[2]]["Normalized_Score"].min()
    md_th = window[window["Cluster"] == order[1]]["Normalized_Score"].min()
    lo_th = window[window["Cluster"] == order[0]]["Normalized_Score"].min()

    def to_tier(s):
        if s >= vh_th:
            return "Very High"
        if s >= hi_th:
            return "High"
        if s >= md_th:
            return "Medium"
        if s >= lo_th:
            return "Low"
        return "Very Low"

    df["Priority_Category"] = df["Normalized_Score"].apply(to_tier)
    out_file = os.path.join(RESULTS_DIR, f"case_study_{model_label.replace(' ', '_')}.xlsx")
    df.to_excel(out_file, index=False)
    return df


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------
def main():
    (
        g_relabeled,
        id2cui,
        cui2id,
        node_types,
        full_data,
        train_data,
        val_data,
        test_data,
        rel_weights,
        num_nodes,
        sem_in_dim,
        num_relations,
    ) = load_graph_and_splits(GRAPH_PATH, PRIMARY_SEED)

    records = []
    primary_models = {}

    for seed in SEEDS:
        m_base, r_base_fixed, r_base_cal = run_jepa(
            seed, False, False, 0.20, 10, False,
            train_data, val_data, test_data, rel_weights, num_nodes, sem_in_dim, num_relations
        )
        _, _, r_base_joint = run_jepa(
            seed, False, False, 0.20, 10, True,
            train_data, val_data, test_data, rel_weights, num_nodes, sem_in_dim, num_relations
        )
        m_mod, _, r_mod = run_jepa(
            seed, True, True, 0.25, 14, True,
            train_data, val_data, test_data, rel_weights, num_nodes, sem_in_dim, num_relations
        )

        for name, res in [
            ("Graph-JEPA (Baseline, fixed 0.50)", r_base_fixed),
            ("Graph-JEPA (Baseline + val tau*)", r_base_cal),
            ("Graph-JEPA (Baseline + joint ckpt + val tau*)", r_base_joint),
            ("Graph-JEPA (Modified)", r_mod),
        ]:
            records.append({
                "Model": name, "Seed": seed,
                "ROC-AUC": res[0] * 100, "Accuracy": res[1] * 100, "F1": res[2] * 100, "Tau": res[3]
            })

        if seed == PRIMARY_SEED:
            primary_models["Graph-JEPA (Baseline)"] = (m_base, lambda m, d: m.ctx(m.get_features(d.x), d.edge_index, d.edge_type))
            primary_models["Graph-JEPA (Modified)"] = (m_mod, lambda m, d: m.ctx(m.get_features(d.x), d.edge_index, d.edge_type))

    for comp_name in ["DINOv2", "SimCLR", "Barlow Twins", "VICReg", "SimSiam", "BYOL"]:
        for seed in SEEDS:
            m_comp, r_comp = run_comparator(
                comp_name, seed, train_data, val_data, test_data, rel_weights, num_nodes, sem_in_dim, num_relations
            )
            records.append({
                "Model": comp_name, "Seed": seed,
                "ROC-AUC": r_comp[0] * 100, "Accuracy": r_comp[1] * 100, "F1": r_comp[2] * 100, "Tau": r_comp[3]
            })
            if seed == PRIMARY_SEED:
                if comp_name == "DINOv2":
                    emb_fn = lambda m, d: m.student_backbone(m.get_features(d.x), d.edge_index, d.edge_type)
                elif comp_name == "BYOL":
                    emb_fn = lambda m, d: m.online_encoder(m.get_features(d.x), d.edge_index, d.edge_type)
                else:
                    emb_fn = lambda m, d: m.encoder(m.get_features(d.x), d.edge_index, d.edge_type)
                primary_models[comp_name] = (m_comp, emb_fn)

    df_raw = pd.DataFrame(records)
    summary = df_raw.groupby("Model", sort=False).agg(
        AUC_mean=("ROC-AUC", "mean"), AUC_std=("ROC-AUC", "std"),
        Acc_mean=("Accuracy", "mean"), Acc_std=("Accuracy", "std"),
        F1_mean=("F1", "mean"), F1_std=("F1", "std"),
    ).reset_index()
    summary["ROC-AUC (%)"] = summary.apply(lambda r: f"{r['AUC_mean']:.2f} ± {r['AUC_std']:.2f}", axis=1)
    summary["Accuracy (%)"] = summary.apply(lambda r: f"{r['Acc_mean']:.2f} ± {r['Acc_std']:.2f}", axis=1)
    summary["F1 (%)"] = summary.apply(lambda r: f"{r['F1_mean']:.2f} ± {r['F1_std']:.2f}", axis=1)

    excel_out = os.path.join(RESULTS_DIR, "multiseed_benchmark_and_ablation.xlsx")
    with pd.ExcelWriter(excel_out) as writer:
        summary[["Model", "ROC-AUC (%)", "Accuracy (%)", "F1 (%)"]].to_excel(writer, sheet_name="Summary", index=False)
        df_raw.to_excel(writer, sheet_name="Per_Seed_Raw", index=False)

    if UMLS_API_KEY:
        for label, (mdl, fn) in primary_models.items():
            run_lung_case_study(label, mdl, fn, g_relabeled, id2cui, cui2id, node_types, full_data)
    else:
        print("UMLS_API_KEY not set; skipping live UMLS/PubMed resolution for case study.")


if __name__ == "__main__":
    main()