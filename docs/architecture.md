# Architecture du scoring CRM

Le service FastAPI sert le modèle `olist-logistic-v1` et les
contributions SHAP. Le traitement RFM s’appuie sur les commandes
déjà livrées à la date du score. La cible mesure le rachat à 90 jours,
avec 30 jours de confirmation de livraison. L’entraînement Olist et
l’export sont réalisés en amont du service.

```mermaid
flowchart LR
    Olist["CSV Olist"] --> RFM["Cohortes et variables RFM"]
    RFM --> Modele["Logistique et référence SHAP"]
    Modele --> JSON["Artefact JSON versionné"]
    JSON --> API["FastAPI · health, predict, explain"]
    API --> Docker["Image Docker"]
    Docker --> Registry["Artifact Registry"]
    Registry --> Run["Cloud Run"]
    RFM --> Ref["Fenêtre de référence"]
    Ref --> Audit["Audit de dérive PSI"]
    Obs["Fenêtre de service agrégée"] --> Audit
```

- **API.** `/predict` renvoie une probabilité brute de rachat. Le
  classement soutient un ciblage à budget fixe. `/explain` décompose le
  score en log-odds et `/health` indique le modèle chargé.
- **Suivi.** Le Python d’audit lit deux fenêtres RFM. Le PSI mesure la
  stabilité des entrées. L’évolution de la PR-AUC ou du Brier demande des
  cibles arrivées à maturité.
- **Expériences locales.** Docker Compose lance le service et MLflow.
  SQLite et les artefacts MLflow résident dans un volume nommé.
- **Déploiement.** GitHub Actions contrôle les PR, puis construit une image
  identifiée par le SHA sur `main`. Cloud Run reçoit le digest publié.
  L’identité de déploiement est distincte de l’identité d’exécution.

Voir le [quickstart local](../README.md#lancer-lapi-et-mlflow-avec-docker-compose)
et le [guide Google Cloud](deploiement-gcp.md).
