# 0004. Garder un chemin de référence et comparer bit à bit

- **Statut** : acceptée
- **Date** : 2026-12-18
- **Tickets et PR liés** : #8, #9

## Contexte

Le moteur de Mistral 5 Nano a plusieurs chemins qui doivent donner le même résultat : le processeur et le GPU, la lecture du
prompt jeton par jeton et par blocs, un prompt relu en entier ou repris d'un état gardé. Un chemin plus rapide qui change un
bit change parfois le texte généré, sans qu'aucune erreur ne le signale.

## Décision

Le chemin le plus simple (le processeur, un jeton à la fois) reste dans le code comme **référence**. Un chemin plus rapide
est accepté quand ses résultats sont comparés à ceux de la référence : bit pour bit quand l'arithmétique est la même et
dans le même ordre (les produits par blocs `matmulBf16` et `matmulMxfp4` contre les noyaux `matvec`), sinon par les jetons
générés sur le vrai modèle, en précisant la différence admise.

## Alternatives écartées

- **Comparer seulement le texte final** : une dérive numérique petite passe inaperçue jusqu'à ce qu'un prompt la révèle.
- **Supprimer la référence une fois le chemin rapide validé** : on ne pourrait plus savoir lequel des deux a changé quand un test échoue.

## Conséquences

Le code garde deux chemins pour une même opération, et le plus lent doit rester correct. La fusion des étapes d'une
sous-couche sur le GPU (#8) devra se comparer au moteur du processeur de la même façon.
