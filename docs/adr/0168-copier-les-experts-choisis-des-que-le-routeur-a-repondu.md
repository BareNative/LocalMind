# 0168. Copier les experts choisis dès que le routeur a répondu

- **Statut** : proposée
- **Date** : 2026-12-30
- **Tickets et PR liés** : #403, #493 ; complète les ADR [0125](0125-copier-d-avance-les-experts-probables-du-bloc-suivant.md) et [0134](0134-copier-les-experts-par-les-moteurs-de-copie.md)

## Contexte

Pendant qu'un prompt est lu, la carte copie d'avance les experts que le bloc suivant demandera probablement. Sur un prompt de 2 077 jetons, d'après les compteurs, environ 211 experts sont devinés par bloc et 148 servent. Une soixantaine sont copiés pour rien. Environ 55 autres manquent encore : le programme des experts les copie lui-même, et la carte attend.

Donner plus de place aux experts devinés ralentit la lecture (1 464 à 1 363 jetons/s, une course) : le lien est alors occupé plus longtemps que la carte ne calcule.

Depuis l'ADR [0159](0159-lire-les-premiers-resultats-d-un-programme-avant-sa-fin.md), l'hôte connaît les experts choisis avant que la carte ait calculé le mélangeur.

## Décision

- **`bringAhead()` ne devine plus que deux cinquièmes de sa place**, avec les experts les plus probables.
- **Dès que le routeur a répondu, les experts choisis qui manquent partent dans un second envoi**, par les mêmes files, dans la place restante. La carte calcule pendant ce temps le mélangeur et les experts qu'elle a déjà.
- Ceux qui dépassent la place restent copiés par le programme, comme avant.
- `Device::bringExperts` accepte un second envoi sans attendre le premier.

Seul change l'endroit où un expert est lu, jamais ce qui est calculé.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano.

La part devinée, modèle chargé une fois, quatre lectures de chaque texte par valeur dans un ordre tiré au sort, médianes en jetons/s. Le cache s'adapte aux textes au fil des lectures, d'où des vitesses plus hautes que dans le second tableau :

| Part devinée | Prose courte | Code court | Français court |
|---|---:|---:|---:|
| 0,3 | 2 023 | 2 007 | 1 994 |
| **0,4** | 2 030 | 1 993 | 1 991 |
| 0,5 | 1 990 | 1 969 | 1 971 |
| 0,6 | 1 956 | 1 976 | 1 935 |
| 1 (comme avant) | 1 849 | 1 876 | 1 866 |

Rien deviner est bien plus lent (1 097 jetons/s, une course). Sans les moteurs de copie, 0,4 est aussi le meilleur choix ou à 1 % du meilleur, pour un gain de 0 à 3 %. Un seul réglage sert donc aux deux cas.

Les deux versions en alternance, un chargement par course, 64 jetons générés, mêmes réponses :

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 2 077 jetons | 1 346 ; 1 341 | 1 569 ; 1 564 |
| Code, 2 077 jetons | 1 346 ; 1 360 | 1 506 ; 1 482 |
| Français, 2 077 jetons | 1 342 ; 1 316 | 1 575 ; 1 490 |
| Prose, 11 439 jetons | 1 913 ; 1 915 | 1 998 ; 2 006 |

La part vient de cette seule carte et de ce seul lien.

## Alternatives écartées

- **Une place plus grande ou plus petite** : 0,7 fois la place perd 6 à 7 % ; 1,3 et 1,7 fois ne gagnent rien de net, et prennent des places au cache.
- **Reprendre la place des experts devinés à tort** : il faudrait attendre la fin de leur copie, ou ordonner deux écritures au même endroit.

## Conséquences

- Deux envois peuvent être en route ; un troisième attend les deux premiers.
- Une carte plus rapide face au même lien, ou un lien plus lent, pourrait préférer une autre part.
