# 0055. Garder l'arène paginable sous Windows, le refus de verrouiller étant sans coût

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #174, #279 ; complète l'ADR 0053

## Contexte

L'[ADR 0053](0053-ne-pas-verrouiller-l-arene-des-experts.md) garde l'arène des experts paginable, faute de connaître ce que
coûte le repli quand le système refuse de la verrouiller, et ce que verrouiller retire aux autres programmes. Sous Windows,
`VirtualLock` est borné par la taille de travail minimale du processus, que le processus peut relever lui-même.

## Décision

Le moteur garde une arène paginable sous Windows et ne relève pas sa taille de travail. `--arena-paging` mesure les deux
arènes, le refus et le verrouillage après relèvement.

## Alternatives écartées

- **Relever la taille de travail et verrouiller l'arène** : possible sans droits d'administrateur, et l'arène verrouillée ne
  varie pas sous pression (0,26 ms par expert). Mais la différence n'apparaît qu'à une pression de la taille de la mémoire
  libre ; en dessous, les deux arènes se valent. Verrouiller promet au moteur une mémoire que les autres programmes ne
  peuvent plus reprendre, et cet effet n'est pas mesuré.
- **Essayer de verrouiller à la taille de travail par défaut** : toujours refusé dès le premier expert.

## Conséquences

Le repli est connu : un refus coûte moins d'une milliseconde et laisse l'arène paginable. Sous une pression de 100 % de la
mémoire libre, relire un expert paginable peut coûter bien plus que le relire du SSD (p99 de 24 ms en médiane des courses,
contre 2,5 à 2,9 ms). La pression de 125 % reste à mesurer. À revoir avec une mesure de ce que le verrouillage coûte aux
autres programmes, ou un moteur qui sait rendre la mémoire verrouillée quand elle manque.

## Mesures

Dans le [bilan des lectures](../inference/lectures-bilan.md#arène-paginable-ou-verrouillée-1).
