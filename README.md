NeoLM
===

Projet expérimental de modèle de langage léger explorant des architectures non-Transformer.

### Table of Contents

- [Objectifs](#objectives)
- [Philosophie](#philosophy)
- [Statut actuel](#current-status)
- [But](#goal)
- [Historique des modèles](#models-history)
- [Structure du dépôt](#-note)

## Objectifs

NeoLM est un projet expérimental visant à construire progressivement des modèles de langage capables de rivaliser avec les premiers modèles basés sur les Transformers, tels que GPT2/3, tout en restant efficaces et exécutables sur du matériel grand public.

Le projet suit une approche de recherche incrémentale, où les performances et la complexité architecturale sont améliorées étape par étape grâce aux résultas des versions précédantes.

L'objectif est de construire des modèles qui :
- s'exécutent sur des GPU grand public (comme des GPU RTX 3060/4060/4070/5090... et équivalentes)
- reposent sur des architectures récurrentes et basées sur la mémoire avec des fonctionnalités d'expérimentation au lieu d'une self-attention complète
- progressent régulièrement en termes de capacités au fil des versions itératives

## Philosophie

NeoLM n'est pas un produit fini ni un projet serieux visant à révolutionner le domaine, mais plutôt un bac à sable géant de tests pour voir ce qui est possible ou non.

Chaque version du modèle introduit :
- de nouvelles idées architecturales
- des mécanismes de mémoire améliorés
- une meilleure stabilité d'entraînement
- de meilleurs capacités de compréhension du langage

## Statut actuel

Le projet en est aux premiers stades expérimentaux, en se concentrant sur :
- le traitement léger des tokens
- des capacités de génération de langage basiques

Attention ! : Les modèles sont uniquement pré entrainé et non pas fine-tuned pour en faire des chat bots ! Ils sont uniquement en mesures de completer des sequences de tokens.

## But

L'objectif à long terme est de construire une famille de modèles qui s'approchent progressivement des performances des premiers grands modèles de langage (tels que GPT-2 voir 3), tout en utilisant nettement moins de ressources de calcul.

## Historique des modèles

| Modèle | Statut | Description | README | Journal de recherche |
| ------ | ------ | ----------- | ------ | -------------------- |
| `nlm/v_1_0_0` | Non dispoible | Premier prototype avec accumulation progressive du contexte | - | - |
| `nlm/v_1_1_0` | Disponible (En entrainement) | Amélioration de la mémoire avec conservation adaptative du contexte | [Voir](/motor/models/v_1_1_0/RESEARCH_LOG.md) | [Journal](/motor/models/v_1_1_0/RESEARCH_LOG.md) |
