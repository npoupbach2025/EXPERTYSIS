# Assistant IA Expertisys

## Description du projet

Cette maquette Python présente un assistant conversationnel simple, propre et professionnel pour l’entreprise fictive Expertisys. L’objectif est de montrer, dans une interface Streamlit, comment un modèle LLM peut répondre à des questions, générer du texte, reformuler, compléter une idée et donner des conseils simples de support ou de cybersécurité.

## Objectif de la maquette

Le but est de disposer d’une démonstration claire pour un projet universitaire en IA, facile à lancer, facile à comprendre et adaptée à une soutenance devant jury.

## Fonctionnalités

- Répondre à une question.
- Générer du texte.
- Réécrire un texte selon un style choisi.
- Compléter une idée.
- Donner des conseils simples de cybersécurité.
- Répondre comme un assistant support Expertisys.

## Modèle utilisé

Le modèle principal est `google/flan-t5-small`.

### Justification du choix

Le modèle google/flan-t5-small est retenu pour cette maquette car il est léger, simple à utiliser localement et adapté aux tâches de type instruction comme la question-réponse, la reformulation, la génération courte et la complétion. Il est plus pertinent qu’un modèle GPT-2 classique pour suivre des consignes, tout en restant moins coûteux en ressources qu’un grand modèle.

## Installation

```bash
pip install -r requirements.txt
```

## Lancement

```bash
streamlit run app.py
```

La première exécution peut être un peu lente car Hugging Face doit télécharger le modèle.

## Structure du projet

```text
expertisys_agent/
├── app.py
├── requirements.txt
├── README.md
└── src/
    ├── model.py
    ├── prompts.py
    └── utils.py
```

## Limites du prototype

- Il s’agit d’une maquette pédagogique, pas d’un produit en production.
- Le modèle peut produire des réponses imparfaites selon la formulation du prompt.
- Aucun fine-tuning lourd n’est effectué par défaut.
