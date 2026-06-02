<div align="center">

# 🧠 Parallélisme en Deep Learning
### Data Parallelism vs Model Parallelism

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-MNIST-blue?style=flat-square)
![Accuracy](https://img.shields.io/badge/Accuracy-~99%25-brightgreen?style=flat-square)

*Étude comparative sur CNN & MNIST*

**GT02 — Hanane Ayar · Soumia Zahir · Maroua Karroum**

</div>

---

## 📌 À propos

Ce projet implémente et compare pas-à-pas deux techniques fondamentales de calcul distribué en Deep Learning avec **PyTorch** :

| Technique | Principe |
|-----------|----------|
| **Data Parallelism** | Le modèle est répliqué sur chaque GPU. Chaque GPU traite une portion différente du batch, les gradients sont synchronisés via All-Reduce. |
| **Model Parallelism** | Le modèle est découpé en blocs séquentiels. Chaque bloc réside sur un périphérique distinct, les activations transitent entre eux. |

> Les scripts fonctionnent en **simulation CPU** ou sur machine **multi-GPU** sans aucune modification de code.

---

## 🗂️ Structure du projet

```
📦 parallelisme-deep-learning
 ┣ 📓 model_base.ipynb           → Étape 1 — CNN baseline (référence)
 ┣ 📓 data_parallelism.ipynb     → Étape 2 — Data Parallelism (nn.DataParallel)
 ┣ 📓 model_parallelism.ipynb    → Étape 3 — Model Parallelism (découpage manuel)
 ┣ 📓 benchmark.ipynb            → Étape 4 — Benchmark comparatif + graphiques
 ┣ 📓 scalabilite.ipynb          → Étape 5 — Scalabilité (batch size & époques)
 ┣ 🖼️  scalabilite.png           → Graphiques de scalabilité générés
 ┗ 📄 guide_parallelisme_etudiants.docx  → Guide pédagogique complet
```

---

## ⚙️ Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/<votre-user>/parallelisme-deep-learning.git
cd parallelisme-deep-learning

# 2. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 3. Installer les dépendances
pip install torch torchvision matplotlib numpy jupyter
```

> 💡 Le dataset MNIST est téléchargé automatiquement dans `./data/` au premier lancement.

---

## 🚀 Utilisation

Lancez Jupyter puis exécutez les notebooks **dans l'ordre** :

```bash
jupyter notebook
```

| # | Notebook | Ce que vous apprenez |
|---|----------|----------------------|
| 1 | `model_base.ipynb` | Baseline CNN — entraînement standard |
| 2 | `data_parallelism.ipynb` | Wrapper `nn.DataParallel`, ajustement du batch |
| 3 | `model_parallelism.ipynb` | Découpage manuel du réseau, transfert `.to(device)` |
| 4 | `benchmark.ipynb` | Comparaison temps / accuracy sur les 3 approches |
| 5 | `scalabilite.ipynb` | Impact du batch size (32/64/128/256) et des époques (1/3/5) |

---

## 🧠 Architecture CNN

```
Input (1 × 28 × 28)
  ──▶  Conv2d(1→16, 3×3)  ──▶  ReLU  ──▶  MaxPool2d(2×2)
  ──▶  Conv2d(16→32, 3×3) ──▶  ReLU  ──▶  MaxPool2d(2×2)
  ──▶  Flatten  ──▶  Dropout(0.25)
  ──▶  Linear(1568→128)   ──▶  ReLU
  ──▶  Linear(128→10)
```

### Découpage pour le Model Parallelism

```
┌─────────────────────────────┐    ┌─────────────────────────────┐
│  partie_conv  (appareil_1)  │───▶│   partie_fc   (appareil_2)  │
│  Conv1 · Conv2 · ReLU · Pool│    │  Dropout · FC1 · ReLU · FC2 │
└─────────────────────────────┘    └─────────────────────────────┘
       cuda:0  (ou cpu)                    cuda:1  (ou cpu)
```

---

## 🔑 Points clés d'implémentation

<details>
<summary><b>Data Parallelism — la ligne essentielle</b></summary>

```python
device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
nb_gpus = torch.cuda.device_count()

model = CNN()
if nb_gpus > 1:
    model = nn.DataParallel(model)   # ← distribue le batch sur tous les GPUs
    batch_size = 64 * nb_gpus        # ajuster le batch globalement
model = model.to(device)
```

</details>

<details>
<summary><b>Model Parallelism — le transfert inter-appareils</b></summary>

```python
def forward(self, x):
    x = self.partie_conv(x.to(self.dev1))  # calcul sur appareil 1
    x = x.view(x.size(0), -1)              # flatten
    x = x.to(self.dev2)                    # ← transfert vers appareil 2
    return self.partie_fc(x)               # calcul sur appareil 2
```

</details>

---

## 📊 Résultats

> Conditions : 3 époques · batch size 64 · lr 0.001 · simulation CPU

| Approche | Temps total | Accuracy | Temps/époque |
|----------|:-----------:|:--------:|:------------:|
| Base | ~145 s | ~98.6 % | ~48 s |
| Data Parallelism | ~147 s | ~98.8 % | ~49 s |
| Model Parallelism | ~152 s | ~98.9 % | ~51 s |

> ⚠️ Sur CPU, l'overhead d'orchestration annule le gain de vitesse. Les bénéfices réels apparaissent sur des configurations **multi-GPU**.

### Analyse de scalabilité

![Analyse de scalabilité](scalabilite.png)

- **Temps/époque vs batch size** — diminue avec des batchs plus grands (moins de steps par époque).
- **Accuracy vs batch size** — légèrement inférieure à batch=256 sans ajustement du learning rate.
- **Convergence** — les trois approches atteignent ~98.8–99.0 % en 5 époques.
- **Temps total vs époques** — scaling quasi-linéaire et homogène entre les trois approches.

---

## 📚 Rappel théorique

**Data Parallelism** — adapté quand le modèle tient en mémoire mais les données sont volumineuses. Chaque GPU calcule ses gradients en autonomie ; une opération **All-Reduce** les synchronise avant la mise à jour des poids.

**Model Parallelism** — indispensable quand le modèle est trop grand pour un seul GPU. Les activations intermédiaires transitent d'un appareil à l'autre à chaque forward pass. Un découpage déséquilibré génère des **pipeline bubbles** (temps d'attente entre appareils).

---

## 📋 Hyperparamètres par défaut

| Paramètre | Valeur |
|-----------|:------:|
| Epochs | 3 |
| Batch size | 64 |
| Learning rate | 0.001 |
| Optimiseur | Adam |
| Loss | CrossEntropyLoss |
| Dataset | MNIST — 60 000 train / 10 000 test |

---

<div align="center">

Réalisé dans le cadre d'un TP pédagogique sur le parallélisme en Deep Learning

</div>
