# Équivalence avec Azure Pipelines

L’[exemple YAML](azure-pipelines.example.yml) reprend les commandes de
contrôle de GitHub Actions. Il s’agit d’un pipeline de validation
manuel à pointer vers le dépôt depuis Azure DevOps.

| Rôle | GitHub Actions | Azure Pipelines |
| --- | --- | --- |
| Agent Linux | `runs-on: ubuntu-latest` | `pool.vmImage: ubuntu-latest` |
| Python | `actions/setup-python` | `UsePythonVersion@0` |
| Étape Shell | `run` | `bash` |
| Qualité des PR | `pull_request` | Politique de validation de branche pour Azure Repos |
| Authentification GCP | Jeton OIDC GitHub | Fédération à configurer pour la connexion de service Azure |

Les commandes Poetry, Ruff, mypy et pytest restent identiques. Le
démonstrateur de déploiement utilise GitHub Actions.
