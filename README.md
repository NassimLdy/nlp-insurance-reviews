# NLP — Analyse de sentiment sur 34 388 avis clients d'assurance

Projet NLP (ESILV DIA4, 2025/2026) réalisé avec Paul-Adrien Lu-Yen-Tung.
Pipeline complet sur des avis d'assureurs en français : exploration, nettoyage, résumé, recherche, topic modeling, embeddings et classification de sentiment (positif / neutre / négatif).

## Contenu du notebook

| Étape | Méthodes |
|---|---|
| Exploration & nettoyage | pandas, correction orthographique, n-grams, WordCloud |
| Résumé, QA, traduction | résumé extractif (TF-IDF + cosinus), modèles Hugging Face |
| Recherche | BM25 (`rank_bm25`) |
| Topic modeling | LDA (gensim), visualisation des thèmes |
| Embeddings | Word2Vec, t-SNE, GloVe pré-entraîné |
| Classification | TF-IDF + LR / SVM / Naive Bayes, Word2Vec + LR, LSTM, CNN 1D, BART zero-shot |
| Interprétation | matrice de confusion, analyse d'erreurs, mots influents, SHAP, croisement LDA × prédictions |

## Résultats (test set de 6 878 avis)

| Modèle | Accuracy |
|---|---|
| CNN 1D | 73,6 % |
| TF-IDF + Naive Bayes | 72,9 % |
| LSTM | 72,6 % |
| Word2Vec + LR | 71,3 % |
| TF-IDF + LR | 71,0 % |
| TF-IDF + SVM | 69,5 % |
| BART zero-shot | 54,0 % |

Le TF-IDF + Naive Bayes reste à moins d'un point du CNN pour un entraînement en moins d'une seconde. L'écart entre modèles est faible : la difficulté vient surtout des avis neutres, ambigus.

## Lancer le notebook

Le notebook est écrit pour Google Colab. Il demande d'importer une archive ZIP de 35 fichiers Excel (1 000 avis chacun), qui n'est pas incluse dans ce dépôt.

```bash
pip install -r requirements.txt
```

## Stack

Python · pandas · scikit-learn · gensim · NLTK · TensorFlow/Keras · Transformers · SHAP
