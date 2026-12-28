# 0128. Calculer les experts d'un prompt par les matrices coopératives

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète les ADR [0099](0099-lire-les-prompts-par-matrices-cooperatives.md) et [0102](0102-lire-les-prompts-par-grands-morceaux.md)

## Contexte

Une fois les produits du tronc accélérés (ADR 0127), les experts sont le premier poste de la carte pendant un prompt : environ 0,8 s sur 3,0 pour 2 077 jetons. Leur shader additionne les termes un par un
pour donner à chaque jeton les bits qu'il aurait seul. Les matrices coopératives, dont les autres produits du prompt se servent déjà, ne gardent pas cet ordre.

## Décision

- **`Program::groupedProducts` prend un drapeau `reordered`**, comme `matmat` : l'appelant accepte que l'appareil ordonne les sommes à sa façon. Sur un appareil sans ces produits, il ne change rien.
- **`grouped_coopmat.comp`** calcule 64 lignes d'un expert pour les 16 jetons au plus d'un travail. Les codes E2M1 et les entrées passent en BF16, ce qui est exact pour les uns comme pour les autres, et
  chaque somme de 32 colonnes prend ensuite l'échelle de sa ligne.
- **Le moteur lève le drapeau pour les jetons d'un prompt dont personne ne veut les logits**, donc aux mêmes endroits que l'ADR 0099. Le dernier jeton et les jetons générés gardent leurs bits.
- **Les bits d'un jeton ne dépendent ni de sa place ni de ses voisins** : `tests/GpuStepTests.cpp` le vérifie. La réponse ne dépend donc pas du découpage du prompt.
- **Un pilote qui refuse ce shader garde l'ancien**, qui reste la référence des tests. Les experts dont les activations ne sont pas arrondies en FP8 le gardent aussi : BF16 ne tiendrait pas leurs entrées.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance.

| Prompt | Avant (jetons/s) | Après (jetons/s) |
|---|---:|---:|
| Français, 2 077 jetons | 684 | 764 |
| Prose, 2 077 jetons | 690 | 760 |
| Code, 2 077 jetons (prototype) | 678 | 766 |
| Prose, 11 439 jetons (prototype) | 648 | 703 |

Par les horodatages de la carte, sur le texte français, le second produit des experts du cache passe de 0,53 à 0,25 s, le premier de 0,27 à 0,20 s.

### Justesse

Le juge de l'[ADR 0106](0106-aussi-bon-que-strata.md) a relu les réponses aux 30 textes du travail figé. Celles de Strata sont celles du 27 décembre. Verdict : **`undecided`**.

| | Strata | Vulkan, 27 décembre | Vulkan, avec ces produits | Permis |
|---|---:|---:|---:|---:|
| Regret moyen (nat par jeton) | 0,00757 | 0,00646 | 0,00687 | |
| Écart avec Strata | | −0,0011 [−0,0036 ; 0,0012] | −0,0007 [−0,0037 ; **0,0022**] | 0,002 |
| Jetons que le juge aurait choisis | 97,2 % | 97,1 % | 97,0 % | |
| Écart avec Strata, en points | | −0,05 [−0,53 ; 0,43] | −0,18 [−0,87 ; 0,43] | −1 |
| Questions justes, sur 24 | 22 | 22 | 23 | 1 de moins |

Aucun écart mesuré ne dépasse sa marge, mais le haut de l'intervalle du regret, 0,00224, sort de la sienne. Un texte y compte plus que les autres : à `french-6`, que les trois manquent, le moteur raisonne
maintenant jusqu'à la limite de 1 024 jetons, comme HIP le 27 décembre. Sur ces 30 textes, ce chemin n'est
donc pas départagé.

Trente questions ont ensuite été ajoutées au travail figé, écrites avant qu'un moteur les lise, pour un seul examen de plus et aux mêmes marges ([ADR 0129](0129-ajouter-trente-questions-au-travail-fige.md)).
Verdict sur les 60 textes : **`pass`**.

| | Strata | Vulkan, avec ces produits | Permis |
|---|---:|---:|---:|
| Regret moyen (nat par jeton) | 0,00706 | 0,00581 | |
| Écart avec Strata | | −0,0013 [−0,0035 ; 0,0009] | 0,002 |
| Jetons que le juge aurait choisis | 97,1 % | 97,3 % | |
| Écart avec Strata, en points | | +0,16 [−0,42 ; 0,76] | −1 |
| Questions justes, sur 54 | 51 | 53 | 1 de moins |

**Ce chemin est aussi juste que Strata**, à ces marges.

## Alternatives écartées

- **Garder les bits** : l'ancien shader est au bout de ce que l'ordre des sommes permet. Des étapes plus grandes ou plus petites, des lignes décalées en mémoire et la lecture de plusieurs entrées à la
  fois n'ont rien donné.
- **Ranger d'abord les entrées en BF16**, comme pour les produits du tronc : les entrées d'un travail sont dispersées, chaque groupe les réunit donc lui-même dans sa mémoire partagée.

## Conséquences

- Les réponses à un prompt changent une fois, sur les appareils qui ont ces produits.
- HIP, CUDA, D3D12 et Metal ne changent pas.
