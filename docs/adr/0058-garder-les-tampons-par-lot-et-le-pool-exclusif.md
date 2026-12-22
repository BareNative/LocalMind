# 0058. Garder les tampons par lot d'experts et un pool de threads exclusif

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #207

## Contexte

L'[ADR 0056](0056-garder-les-allocations-et-le-niveau-c23-du-chemin-processeur.md) avait écarté la réutilisation des tampons
d'après une mesure globale de `malloc`, sans comparer les variantes que #207 cite : des tampons gardés, ou un seul bloc par lot
lu par des vues C++23. La contention n'avait pas été mesurée : `parallelFor` n'exécute qu'une région à la fois, et avec la
carte ou le préchargement, le thread des experts et celui du moteur le demandent ensemble.

## Décision

Nous gardons les tampons alloués par tâche et le pool exclusif.

## Mesures

Apple M2 (4 cœurs rapides et 4 économes, 16 Go), Clang de Homebrew.

**Tampons.** Scénario `Cost of the buffers and of the dispatch of an expert batch` (`LOCALMIND_TEST_TIMING=1`) : les dix
experts entiers d'un token sur 8 threads, meilleure de 40 passes, trois exécutions. Les trois variantes donnent les mêmes bits.

| Tampons | Temps du lot |
| --- | --- |
| Alloués par tâche et par expert (actuel) | 696 à 706 µs |
| Gardés par thread | 694 à 702 µs |
| Un bloc par lot, lu par des vues | 642 à 697 µs |

Les allocations seules prennent 2,5 à 3 µs par lot, soit moins de 1 % ; envoyer dix tâches vides à un pool endormi prend 19 à
30 µs en médiane. Le minimum à 642 µs du bloc unique n'est apparu que dans une exécution sur trois.

**Contention.** Des compteurs ajoutés au pool le temps de la mesure, non gardés, sur Mistral 5 Nano (`--run --mtp off
--expert-ram 1`, 24 tokens, la carte tenant 4 Gio en charge mixte), trois exécutions par ligne, chargement compris.

| Charge | Régions | Attentes de plus de 100 µs | Attente cumulée | Génération |
| --- | --- | --- | --- | --- |
| CPU seul | 14 712 | 1 303 à 1 312 | 7,7 à 8,9 s | 19,7 à 24,2 s |
| Mixte | 11 805 à 13 764 | 1 054 à 1 246 | 5,9 à 7,2 s | 21,2 à 24,6 s |
| Mixte, `--no-prefetch` | 8 677 à 10 637 | 0 ou 1 | ≤ 1 ms | 26,6 à 33,8 s |

L'attente vient du préchargement, qui lance les experts à côté du mélangeur, et le retirer coûte plus qu'elle.

**Essai : calculer sur place quand le pool est pris.** La région qui trouve le pool occupé s'exécute sur le thread appelant.
Cinq paires avant / après par charge ; la cinquième, perturbée (les deux bras jusqu'à 17 fois plus lents), ne compte pas dans
ce qui suit. En CPU seul, les experts routés passent de 4,8 à 6,4 à 6,7 s, et la génération reste à 0,93 à 1,05 fois celle
d'avant. En charge mixte, la génération va de 0,90 à 1,45 fois celle d'avant. L'essai est écarté.

## Alternatives écartées

- **Tampons gardés par thread ou bloc par lot** : un gain que la mesure ne distingue pas du bruit, pour une durée de vie de plus.
- **Calculer sur place** : mesuré ci-dessus.
- **Plusieurs pools ou vol de travail** : non essayés ; ils demandent de partager les cœurs entre deux régions, et rien ici ne
  dit combien en donner à chacune.

## Conséquences

L'attente du pool reste visible dans les traces. Les mesures sont d'une seule machine, à huit cœurs de deux sortes : sur une
machine à plus de cœurs, la contention est à remesurer.
