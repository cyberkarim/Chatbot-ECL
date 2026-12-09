# 🎓 ChatBot Scolarité : traitement des langues naturelles

Chatbot de type **Questions-Réponses** qui répond aux questions des étudiants et des professeurs sur le **règlement de scolarité de l'École Centrale de Lyon**. Il repose sur une approche **RAG** (Retrieval-Augmented Generation) qui combine la recherche sémantique dans le règlement et la génération de réponses avec **Llama 2**.

> Projet Métier, Option Informatique, École Centrale de Lyon (LIRIS), avril 2024

---

## 📑 Sommaire

- [Aperçu](#-aperçu)
- [Fonctionnalités](#-fonctionnalités)
- [Architecture](#-architecture)
- [Stack technique](#-stack-technique)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Approches explorées](#-approches-explorées)
- [Évaluation et limites](#-évaluation-et-limites)
- [Pistes d'amélioration](#-pistes-damélioration)
- [Auteurs](#-auteurs)
- [Références](#-références)

---

## 🔎 Aperçu

Le chatbot charge le règlement de scolarité (PDF) et le découpe en segments. Il calcule l'embedding de chaque segment et stocke ces vecteurs dans une base indexée. Quand un utilisateur pose une question, le chatbot récupère les segments les plus proches et les donne à un LLM (Llama 2 quantifié), qui rédige une réponse claire et contextualisée.

L'utilisateur échange avec le bot dans une interface web construite avec **Chainlit**.

## ✨ Fonctionnalités

- 💬 Réponses en langage naturel aux questions sur la scolarité
- 📄 Lecture automatique du règlement au format PDF
- ⚡ Recherche rapide des passages pertinents grâce à une indexation par clustering (k-means)
- 🦙 Génération des réponses avec Llama 2 en local, version quantifiée qui tourne sur une machine standard
- 🖥️ Interface web Chainlit :
  - historique des discussions
  - copie de la réponse dans le presse-papier
  - affichage des étapes intermédiaires (*Retrieve* puis *Generate*)
  - nouvelle conversation, mode sombre et autres réglages

## 🏗️ Architecture

```
┌──────────────┐   ┌───────────┐   ┌─────────────┐   ┌──────────────┐   ┌───────────┐
│ Chargement   │──▶│ Splitting │──▶│ Embedding   │──▶│ Indexation   │──▶│ Stockage  │
│ PDF (PyPdf)  │   │ ≤ 500 car.│   │ (MiniLM)    │   │ (k-means/PQ) │   │ vectoriel │
└──────────────┘   └───────────┘   └─────────────┘   └──────────────┘   └─────┬─────┘
                                                                              │
┌──────────────┐   ┌───────────────────┐   ┌──────────────────────────┐       │
│  Réponse     │◀──│ Génération        │◀──│ Récupération des k = 2   │◀──────┘
│  utilisateur │   │ (Llama 2 quantifié)│   │ segments les plus proches│◀── Question
└──────────────┘   └───────────────────┘   └──────────────────────────┘
```

### 1. Découpage des textes (splitting)

- Un segment ne déborde **jamais sur deux paragraphes** différents.
- Chaque segment fait **au plus 500 caractères**.
- Un paragraphe de 500 caractères ou moins forme un segment à lui seul.
- Un paragraphe plus long est coupé de préférence **en fin de phrase**, sinon sur un espace. Aucun mot n'est coupé en deux.
- Les segments successifs d'un même paragraphe **se chevauchent** (*overlap*) pour garder le contexte.

### 2. Embedding

Les segments sont encodés avec **MiniLM**, une version compressée de modèles Transformer (BERT, RoBERTa) obtenue par distillation des relations d'auto-attention. Le modèle est plus petit et plus rapide, avec des performances proches de celles du modèle d'origine.

### 3. Indexation : notre différence avec l'architecture RAG classique

Nous ajoutons une étape d'**indexation** entre l'embedding et le stockage, inspirée de *Billion-scale similarity search with GPUs* :

- **Clustering grossier** : k-means avec `k = √l` clusters (`l` = nombre de segments). On cherche d'abord le centroïde le plus proche de la question, puis on cherche seulement dans ce cluster. La complexité passe de `O(l·d)` à `O(√l·d)`.
- **Quantification produit** (optionnelle, utile quand `l` est très grand) : on fait un second clustering sur le résidu `y − c_y`, découpé en `b` sous-vecteurs. Les distances se calculent alors à l'avance, et la recherche coûte `O(√l·b)`.

### 4. Récupération

La question est encodée avec le même modèle. On cherche les **k = 2** segments qui minimisent la distance euclidienne :

```
k-min_{y ∈ C*} ‖x − q(y)‖²
```

On a choisi `k = 2` parce que les questions sur la scolarité sont généralement courtes.

### 5. Génération

Les segments récupérés sont transmis à **Llama 2** (version **quantifiée** disponible sur Hugging Face). Le modèle en fait une réponse cohérente et lisible.

## 🧰 Stack technique

| Composant            | Outil                                  |
|----------------------|----------------------------------------|
| Langage              | Python                                 |
| Chargement du PDF    | PyPdf                                  |
| Embeddings           | MiniLM                                 |
| Indexation           | k-means et quantification produit      |
| LLM                  | Llama 2 quantifié (Hugging Face)       |
| Interface            | Chainlit                               |

## ⚙️ Installation

> ⚠️ Adapte les noms de fichiers ci-dessous à la structure réelle du dépôt.

```bash
# 1. Cloner le dépôt
git clone <url-du-depot>
cd chatbot-scolarite

# 2. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt
```

Ensuite :

1. Télécharge une version **quantifiée de Llama 2** depuis Hugging Face et place-la dans le dossier prévu (par exemple `models/`).
2. Place le **règlement de scolarité** (PDF) dans le dossier de données (par exemple `data/`).

## 🚀 Utilisation

```bash
# Construire la base vectorielle (découpage, embedding, indexation, stockage)
python ingest.py

# Lancer l'interface
chainlit run app.py
```

Ouvre ensuite l'adresse affichée dans le terminal (par défaut `http://localhost:8000`). Le bot t'accueille avec :

> *« Bonjour, je suis le bot de la scolarité, comment je peux vous aider ? »*

Pose ta question en bas de la page, puis valide avec **Entrée** ou le bouton **Send**.

> ℹ️ La pièce jointe de fichiers n'est pas prise en charge.

## 🧪 Approches explorées

Avant le RAG, nous avons testé plusieurs approches pour comprendre les notions clés du NLP :

| Approche | Principe | Résultat |
|---|---|---|
| **Retrieve simple** | Paires questions-réponses générées par GPT à partir du règlement, puis similarité cosinus sur des embeddings Word2Vec moyennés | ❌ Le contexte n'est pas pris en compte, le vocabulaire est limité et le bot ne fait que restituer des réponses existantes |
| **Seq2seq (LSTM/GRU)** | Encodeur-décodeur, décodage *greedy* ou *beam search* | ⚠️ Un seul vecteur ne suffit pas à résumer une longue séquence |
| **Seq2seq avec attention** | Vecteur de contexte pondéré à chaque étape de décodage | ⚠️ Mieux, mais il faudrait des données annotées |
| **RAG** ✅ | Récupération de passages puis génération par un LLM | ✅ L'approche la plus fiable et la plus performante sur nos données |

Nous avons aussi étudié **Word2Vec** (CBOW, Skip-Gram), **BERT** (MLM, NSP) et implémenté un **beam search** avec un arbre non binaire (voir l'annexe du rapport).

## 📊 Évaluation et limites

Aucune métrique automatique ne convenait, car le LLM peut formuler une même réponse correcte de plusieurs façons. Nous avons donc évalué le chatbot **à la main**, avec de nombreuses questions dont la réponse se trouve dans le règlement.

- ✅ La plupart des réponses sont correctes.
- ⚠️ **Sensibilité à la formulation** : une même question posée autrement peut donner une réponse absente du règlement, c'est-à-dire une réponse inventée par le LLM.
- ⚠️ **Tableaux mal lus** : PyPdf lit mal les données tabulaires. Par exemple, le bot se trompe sur la durée du TFE, qui n'apparaît que dans un tableau.
- ⚠️ **Limites matérielles** (tests sur MacBook Air M1) : génération parfois interrompue en milieu de phrase, problèmes de RAM, réponses qui commencent parfois en anglais.

## 🔭 Pistes d'amélioration

- Traiter à part les **données tabulaires** du règlement.
- Retravailler la **structure du règlement** pour mieux repérer les sujets et les paragraphes de réponse, ce qui faciliterait l'annotation automatique.
- Constituer des **données annotées** et des **corpus en français** pour l'entraînement.
- Mettre en place une **métrique d'évaluation** adaptée aux réponses génératives.

## 📚 Références

1. *Emerging Trends: Word2Vec*, 2016
2. *GloVe: Global Vectors for Word Representation*
3. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*
4. *Siamese CBOW: Optimizing Word Embeddings for Sentence Representations*
5. *Word2Vec Tutorial: The Skip-Gram Model*, 2016
6. *Building Chatbots with Python*, Apress, 2019
7. *Building an Enterprise Chatbot*, 2019
8. *ChatBots: Deep Learning for Natural Language Processing*, Apress, 2018
9. *Machine Learning with TensorFlow*, 2018
10. *Llama 2: Open Foundation and Fine-Tuned Chat Models*, 2023
11. *MiniLMv2: Multi-Head Self-Attention Relation Distillation for Compressing Pretrained Transformers*, 2020
12. *Billion-scale similarity search with GPUs*, 2017
13. *Searching in one billion vectors: Re-rank with source coding*, 2011

---

📄 Le rapport complet du projet est disponible dans `Rapport_CHATBOT.pdf`.
