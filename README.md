# Assistant IA Expertisys

Prototype de maquette pour un assistant conversationnel destiné à l’entreprise fictive Expertisys.

Contexte
-------
Ce projet est une maquette pédagogique pour un mémoire de Master 4 en IA. Il montre comment tester plusieurs modèles LLM localement, comparer leurs performances sur un petit dataset spécifique à Expertisys, et fournir une interface utilisateur simple et professionnelle pour discuter avec l’assistant.

Objectifs
--------
- Générer automatiquement un dataset local pédagogique.
- Tester 4 modèles (distilgpt2, gpt2, google/flan-t5-small et TinyLlama).
- Évaluer automatiquement les modèles selon des critères simples et compréhensibles.
- Sélection automatique du meilleur modèle.
- Interface Streamlit pour discuter avec l’assistant et visualiser les résultats.

Installation
------------
1. Créer un environnement Python (recommandé : 3.9+).
2. Installer les dépendances :

```bash
pip install -r requirements.txt
```

Lancement
--------
```bash
streamlit run app.py
```

La première exécution peut être longue car les modèles Hugging Face seront téléchargés.

Structure du projet
-------------------
```
expertisys_llm_app/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── expertisys_dataset.json
├── src/
│   ├── dataset_builder.py
│   ├── model_loader.py
│   ├── prompt_templates.py
│   ├── inference.py
│   ├── evaluation.py
│   ├── model_selector.py
│   └── utils.py
└── results/
    └── model_comparison.json
```

Limites
------
Ce prototype n’effectue pas de fine-tuning réel. La fonction `simulate_training()` illustre les étapes nécessaires pour préparer des données et comparer des modèles, mais un entraînement réel demande beaucoup plus de données et de ressources.

Conclusion
----------
Cette maquette permet de démontrer devant un jury la méthodologie de comparaison de modèles LLM, la construction d’un dataset pédagogique et la mise en place d’une interface utilisateur professionnelle avec Streamlit.
# Assistant IA Expertisys

## Contexte

Ce projet est une maquette Python complète pour un Master 4 en IA. L’objectif est d’illustrer comment une entreprise fictive appelée Expertisys pourrait utiliser un assistant conversationnel basé sur un LLM pour aider ses clients.

L’assistant doit pouvoir répondre aux questions fréquentes, orienter vers les services de l’entreprise, donner des conseils de cybersécurité, reformuler des textes, compléter des idées et générer du texte à partir d’un prompt.

## Objectifs

- Créer une interface Streamlit claire et professionnelle.
- Générer automatiquement un petit dataset local autour d’Expertisys.
- Charger et tester 4 modèles LLM.
- Évaluer automatiquement les modèles avec un score simple et lisible.
- Sélectionner automatiquement le meilleur modèle.
- Permettre à l’utilisateur de discuter avec le modèle retenu ou d’en tester un autre.

## Fonctionnalités

- Création automatique du dataset local.
- Comparaison automatique des modèles.
- Gestion d’un fallback si un modèle ne peut pas être chargé.
- Affichage des résultats dans Streamlit avec tableau, métriques et graphique.
- Chat simple avec exemples cliquables.
- Explication pédagogique du projet pour une soutenance.

## Modèles testés

- `distilgpt2`
- `gpt2`
- `google/flan-t5-small`
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

## Modèle retenu

Le modèle retenu est choisi automatiquement à partir d’un score global calculé pendant les tests.

En pratique, `google/flan-t5-small` est souvent le meilleur candidat pour ce prototype, car il est plus adapté aux consignes, léger et simple à intégrer. Mais le projet conserve une sélection automatique afin de rester cohérent avec la comparaison réelle des modèles.

## Architecture

```text
expertisys_llm_app/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── expertisys_dataset.json
├── results/
│   └── model_comparison.json
└── src/
    ├── __init__.py
    ├── dataset_builder.py
    ├── evaluation.py
    ├── inference.py
    ├── model_loader.py
    ├── model_selector.py
    ├── prompt_templates.py
    └── utils.py
```

## Installation

1. Installer les dépendances :

```bash
pip install -r requirements.txt
```

2. Lancer l’application :

```bash
streamlit run app.py
```

La première exécution peut être longue, car Hugging Face doit télécharger les modèles et leurs fichiers associés.

## Lancement

- Ouvrir l’application Streamlit.
- Utiliser la barre latérale pour créer le dataset, lancer les tests ou préparer automatiquement le projet.
- Lire l’onglet Comparaison des modèles pour voir les scores.
- Utiliser l’onglet Chat pour interroger l’assistant.

## Explication des tests

Le fichier `data/expertisys_dataset.json` contient environ 30 exemples couvrant cinq tâches :

- question_answering
- cybersecurity
- rewriting
- generation
- completion

Chaque modèle est testé sur plusieurs exemples représentatifs. Les scores sont simples et pédagogiques :

- score mots-clés
- score vitesse
- score longueur
- score tâche
- score global

Le résultat final est sauvegardé dans `results/model_comparison.json`.

## Limites du prototype

- Pas de vrai fine-tuning lourd par défaut.
- Dataset volontairement petit et manuel.
- Évaluation simple, pensée pour être expliquée facilement.
- Résultats dépendants des ressources de la machine locale.

## Conclusion

Ce projet montre qu’un assistant conversationnel peut aider Expertisys à mieux gérer le support client, la cybersécurité et la rédaction de textes professionnels.

Il constitue une base claire, présentable et réaliste pour une démonstration universitaire, tout en restant simple à comprendre et à maintenir.
