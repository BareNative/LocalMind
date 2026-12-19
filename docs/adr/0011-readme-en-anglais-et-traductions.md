# 0011. README en anglais britannique, traduit dans docs

- **Statut** : acceptée
- **Date** : 2026-12-19
- **Tickets et PR liés** : release v0.1

## Contexte

Avec la première version publiée, le `README.md` est la page d'entrée d'un dépôt public. Il était en français, comme le reste
de la documentation, alors que les commits, les tickets et les pull requests sont déjà en anglais.

## Décision

Le `README.md` est en anglais britannique. Ses traductions française, allemande et espagnole sont `docs/README.fr.md`,
`docs/README.de.md` et `docs/README.es.md`, et chacune des quatre pages lie les trois autres. Les captures d'écran sont dans
`docs/images`. Le reste de la documentation (`docs/`, ADR) reste en français.

## Alternatives écartées

- **Garder le README en français** : la première page serait fermée à la plupart des lecteurs.
- **Traduire toute la documentation** : quatre versions de l'architecture et des ADR à tenir à jour, pour peu de lecteurs.

## Conséquences

Un changement du README se reporte dans ses trois traductions, et rien ne le vérifie automatiquement. Un lecteur anglophone
qui suit un lien vers l'architecture ou les ADR arrive sur une page en français. Les captures montrent une interface en
français et sont à refaire quand elle change.
