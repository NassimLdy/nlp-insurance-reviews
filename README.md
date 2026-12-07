# NLP — Analyse de sentiment sur des avis clients d'assurance

Projet NLP (ESILV DIA4, 2025/2026) réalisé avec Paul-Adrien Lu-Yen-Tung.
Pipeline sur ~34 400 avis d'assureurs en français : exploration, nettoyage, résumé, recherche BM25, topic modeling (LDA), embeddings et classification de sentiment (négatif / neutre / positif, dérivé de la note de 1 à 5).

## Contenu du notebook

| Étape | Méthodes |
|---|---|
| Exploration & nettoyage | pandas, stopwords, n-grams, WordCloud, correction orthographique (essai) |
| Résumé, QA, traduction, génération | résumé extractif (TF-IDF + cosinus), RoBERTa (QA), Helsinki-NLP (FR→EN), GPT-2 français |
| Recherche | BM25 (`rank_bm25`) |
| Topic modeling | LDA (gensim / scikit-learn), 6 topics |
| Embeddings | Word2Vec (entraîné sur le corpus), t-SNE, GloVe anglais |
| Classification | TF-IDF + LR / SVM / Naive Bayes, Word2Vec + LR, LSTM, CNN 1D, BART zero-shot |
| Interprétation | matrice de confusion, analyse d'erreurs, coefficients LR, SHAP, croisement LDA × prédictions |

## Résultats (test set de 6 878 avis)

| Modèle | Accuracy | Rappel « neutre » |
|---|---|---|
| CNN 1D | 73,6 % | 0 % |
| TF-IDF + Naive Bayes | 72,9 % | 2 % |
| LSTM | 72,6 % | — |
| Word2Vec + LR | 71,3 % | 1 % |
| TF-IDF + LR | 71,0 % | 2 % |
| TF-IDF + SVM | 69,5 % | 7 % |
| BART zero-shot | 54,0 % (sur 50 avis seulement) | — |

Pour comparaison, prédire toujours « négatif » donne 61,9 %.

## Limites connues

- **Étiquettes biaisées :** environ 10 300 avis n'ont pas de note, et le code les étiquette « négatif ». L'accuracy et surtout la classe « négatif » sont donc gonflées. Correction à faire : `dropna(subset=['note'])` avant de créer la colonne `sentiment`, puis relancer le notebook (les sorties actuelles n'ont pas été relancées).
- La classe « neutre » (10 % des avis) n'est quasiment jamais prédite.
- Les noms des topics LDA ont été donnés à la main et ne correspondent pas tous aux mots-clés réels.
- QA et génération de texte donnent des résultats peu exploitables (voir les cellules d'analyse).
- Le LSTM et le CNN sur-apprennent dès les premières époques.

## Lancer le notebook

Le notebook est écrit pour Google Colab. Il demande d'importer une archive ZIP de 35 fichiers Excel d'avis, qui n'est pas incluse dans ce dépôt.

```bash
pip install -r requirements.txt
```

## Stack

Python · pandas · scikit-learn · gensim · NLTK · TensorFlow/Keras · Transformers · SHAP
