# 0001. Enregistrer les décisions d'architecture

- **Statut** : acceptée
- **Date** : 2026-12-18
- **Tickets et PR liés** : #16

## Contexte

Les raisons des choix de LocalMind vivaient dans les descriptions des pull requests, dans les commentaires du code et dans
`docs/ARCHITECTURE.md`. Les premières se perdent dans l'historique, les deuxièmes ne disent pas ce qui a été écarté, la
troisième décrit l'état présent plus que les choix. Le projet est aussi lu par des outils d'assistance, qui n'ont pas la mémoire
des discussions.

## Décision

Les décisions d'architecture sont écrites dans `docs/adr`, une par fichier, sur le modèle de [0000-modele.md](0000-modele.md).
Elles sont rédigées **en français**, comme `README.md` et `docs/`. Les commits, les pull requests et les tickets restent en anglais.

Une ADR acceptée ne se modifie pas, sauf pour corriger une faute ou ajouter un lien : une décision qui change donne une ADR
qui remplace l'ancienne.

## Alternatives écartées

- **Tout dans `docs/ARCHITECTURE.md`** : le document décrit l'état courant et se réécrit ; il perdrait l'historique des raisons.
- **Les descriptions de pull requests seules** : elles ne se trouvent que si l'on connaît le numéro, et ne sont pas dans le dépôt.

## Conséquences

Un changement qui remet en cause un choix déjà écrit commence par une ADR. La relecture d'une pull request peut demander
l'ADR d'une décision qui n'en a pas. `docs/ARCHITECTURE.md` reste la description de l'état présent et renvoie aux ADR.
