# 0053. Ne pas verrouiller l'arène des experts pour l'instant

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #174, #256

## Contexte

L'arène des experts est de la mémoire paginable : sous pression, le système peut en écrire des pages dans le swap et les
relire, ce qui peut coûter plus que la lecture qu'elle devait épargner. `--arena-paging` compare, pour une arène de 1 Gio,
la relecture de ses experts quand elle est paginable et quand elle est verrouillée.

## Décision

Le moteur garde une arène paginable. `--arena-paging` reste, pour mesurer d'autres machines.

## Alternatives écartées

- **Verrouiller l'arène quand le système le permet** : c'est ce qui supprime le coût mesuré (0,17 ms par expert, avec ou sans
  pression), mais la pression mesurée vient d'autres programmes, que le moteur ne contrôle pas ; verrouiller leur retire de la
  mémoire. Linux ne laisse verrouiller que 8 Mio par défaut à un processus sans droits, Windows demande de relever la taille
  de travail : la voie sûre doit donc retomber sur la mémoire paginable, et ce repli n'a pas été mesuré.

## Conséquences

Sous macOS, sur un Mac de 16 Go qui swappe (12 Gio de pression et plus), relire un expert de l'arène coûte 13 à 14 ms au lieu
de 0,17 : onze fois sa relecture depuis le SSD. La pression de 4 et 8 Gio ne change rien. Un arbitrage entre une arène
verrouillée et la mémoire des autres programmes reste à faire, avec un repli quand la limite refuse ; Linux et Windows n'ont
pas été mesurés.

## Mesures

Dans le [bilan des lectures](../inference/lectures-bilan.md#arène-paginable-ou-verrouillée).
