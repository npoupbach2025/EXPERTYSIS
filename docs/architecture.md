# Architecture Expertisys

## Flux applicatif

```text
Utilisateur -> Frontend Vite -> API FastAPI -> Garde-fous entrée
            -> Base FAQ -> FLAN-T5-small ou fallback -> Garde-fous sortie
            -> Réponse + sources + logs + feedback
```

## Périmètre couvert

- FAQ et support de premier niveau.
- Orientation vers le bon service.
- Conseils cybersécurité généraux.
- Reformulation professionnelle.
- Génération courte.
- Complétion d'idées ou de tickets.

## Garde-fous

- Limitation de taille des messages.
- Détection simple de secrets, données personnelles, prompt injection et demandes offensives.
- Filtrage de sortie.
- Routage humain recommandé pour incidents, fuite, compromission ou sujet juridique.
- Journalisation JSONL avec redaction basique.

## Données

- `backend/app/data/faq.json` : base documentaire locale.
- `backend/app/data/evaluation_dataset.json` : corpus court de test.
- `runtime/logs/conversations.jsonl` : logs de conversations expurgés.
- `runtime/logs/feedback.jsonl` : retours utilisateurs.
