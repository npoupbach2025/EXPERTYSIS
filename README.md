# Assistant IA Expertisys

Prototype d'assistant conversationnel pour Expertisys, basé sur :

- un frontend Vite/React ;
- une API FastAPI ;
- une base FAQ locale ;
- des garde-fous d'entrée/sortie ;
- le modèle recommandé `google/flan-t5-small`.

## Lancement

Une seule commande depuis ce dossier :

```bash
docker compose up --build
```

Puis ouvrir :

- Application : `http://localhost:5173`
- API : `http://localhost:8000/docs`

Le premier lancement peut prendre plus de temps car Docker installe les dépendances et peut télécharger le modèle Hugging Face.

## Structure

```text
backend/              API FastAPI, LLM, FAQ, garde-fous, logs
frontend/             Interface Vite/React
docker-compose.yml    Lancement complet du projet
```

## Arrêt

```bash
docker compose down
```

