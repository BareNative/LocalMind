# 0063. Garder sous Windows le pool de lectures directes, sans entretien du SSD

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #174, #276, #277, #286

## Contexte

Sous Windows, le moteur lit les experts par le pool de fils en lectures sans tampon (`FILE_FLAG_NO_BUFFERING`,
[ADR 0013](0013-lectures-directes-des-experts.md)). L'ADR 0013 avait écarté les ports de complétion sans les mesurer, et
l'[ADR 0027](0027-garder-le-ssd-eveille.md) ne tient le SSD éveillé que sous Linux. Le banc a maintenant les voies `iocp`
(ports de complétion) et `ioring` (`IoRing` de Windows 11).

## Décision

Le moteur garde le pool de lectures directes et ne fait pas de lectures d'entretien sous Windows. `iocp` et `ioring` restent
dans le banc.

## Alternatives écartées

- **Ports de complétion** : au banc, l'attente médiane d'une demande est plus courte de 1,1 à 1,5 ms que celle du pool
  (15 à 25 %). Branchés sur le moteur, ils ne donnent rien : sur cinq paires de courses à routes fixes, le rapport des débits
  va de 0,98 à 1,01 (médiane 0,99), et le processeur passe de 3,3 à 4,1 s.
- **`IoRing`** : les mêmes chiffres que les ports de complétion, à 0,1 ms près en médiane, sur les quatre motifs. Il n'y a
  rien à attendre de la brancher.
- **Projeter les fichiers, ou le cache de pages** : la projection a les attentes les plus longues à la première passe ; le
  cache ne sert que quand les experts relus tiennent encore en mémoire.
- **Des lectures d'entretien** : après une pause, une lecture prend 0,7 à 1,5 ms de plus, et les lectures d'entretien,
  essayées, n'en reprennent rien.

## Conséquences

Rien ne change dans le moteur, et aucune dépendance n'est ajoutée. Pourquoi le gain du banc ne se retrouve pas dans la
génération n'a pas été cherché. Ces chiffres viennent d'un seul poste (i7-8700, NVMe PCIe 3.0, 16 Go) et, de bout en bout,
d'une course à routes fixes : un disque ou un processeur plus rapides, ou une génération qui attend davantage ses lectures,
justifieraient de les reprendre avec `--read-benchmark`.

## Mesures

Dans le [bilan des lectures](../inference/lectures-bilan.md#windows).
