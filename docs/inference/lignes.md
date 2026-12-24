# Lignes par groupe de travail sous Vulkan

[Architecture](README.md) · [Protocole de mesure](mesures.md) · [ADR 0075](../adr/0075-une-ligne-par-groupe-sur-les-cartes-amd-dediees.md)

Un groupe de travail est fait de 64 invocations, qui se partagent les colonnes d'une matrice. Il en calcule une ou plusieurs
lignes, l'une après l'autre. `--rows-per-group` choisit ce nombre, de 1 à 64 ; 0 laisse LocalMind choisir.

| Carte | Choix de LocalMind | Pourquoi |
|---|---:|---|
| AMD dédiée | 1 | mesuré sur RDNA 4 (`gfx1201`), une seule carte |
| Intégrée, NVIDIA, Intel, Apple, logicielle | 64 | rien de mesuré avec moins ; 64 convient à une puce intégrée (#35) |

`--benchmark <modèle> --optimise` essaie 1 et 64 sur la machine, et garde ce qui est nettement plus rapide.

## Ce qui change avec le nombre de lignes

- **La mémoire partagée** d'un groupe : 256 octets par ligne, donc 16 Kio à 64 lignes.
- **L'ordre de lecture des colonnes**, pour les produits BF16 et FP8. À 64 lignes, chaque invocation lit une plage de colonnes.
  En dessous, elles les prennent à tour de rôle, et lisent ensemble des mots voisins.
- **Les derniers bits**, puisque l'ordre des sommes change. L'écart avec le processeur reste au plus de 2,3e-5 dans les tests, sur
  la R9700, et FP8 donne toujours les bits de BF16 sur les mêmes poids.

Depuis l'[ADR 0081](../adr/0081-lire-les-poids-vulkan-par-blocs-de-16-octets.md), une invocation prend à son tour un bloc entier, et les produits des
experts font de même ([mesures](blocs.md)). Les essais de cette page sont d'avant.

## Essais qui ont mené là

Une seule génération par ligne du tableau, en jetons par seconde. Les petits écarts n'y prouvent rien.

| Lignes, ordre, mémoire partagée | Ministral 8B, prompt | Ministral 8B, génération | Mistral 5 Nano, génération |
|---|---:|---:|---:|
| 64, par plages, 16 Kio (avant) | 11,7 | 11 | 16,5 |
| 4, par plages, 16 Kio | 12,2 | 15,4 | 25,2 |
| 4, par plages, 1 Kio | 4,8 | 3,9 | – |
| 64, à tour de rôle, 16 Kio | 13,6 | 6,3 | – |
| 4, à tour de rôle, 1 Kio | 37,6 | 19,3 | 28,0 |
| 2, à tour de rôle, 512 octets | – | – | 29,2 |
| **1, à tour de rôle, 256 octets** | 33,8 | 22,6 | 30,2 |

Les deux changements ne valent qu'ensemble. Moins de lignes sans changer l'ordre divise la vitesse du modèle dense par près de trois.
C'est probablement ce qu'avait vu l'[ADR 0036](../adr/0036-mtp-sur-gpu-mesures-et-seuil.md), qui gardait les mêmes sommes.
Explication vraisemblable, non vérifiée par des compteurs de la carte : 16 Kio par groupe limitent le nombre de groupes en vol ;
une fois cette limite levée, des plages de colonnes font lire à chacun autant de lignes de cache éloignées qu'il a d'invocations.

## Une ligne contre 64, en courses appariées

Dix paires, niveau `quick`, selon le [protocole](mesures.md), le 22 décembre 2026. Ryzen 9 3900X, 92 Gio de RAM, Radeon AI PRO
R9700, Linux 7.0, Mesa 26.2.4 (RADV), GCC 16.1. Horloges laissées au pilote. Un rapport sous 1 est à l'avantage d'une ligne pour
les durées, au-dessus de 1 pour les vitesses.

### Mistral 5 Nano

| Métrique | 64 lignes | 1 ligne | Rapport | Intervalle à 95 % |
|---|---:|---:|---:|---|
| Écart entre jetons, p50 (principale) | 85,5 ms | 55,6 ms | 0,655 | 0,638 à 0,673 |
| Écart entre jetons, p95 | 119,6 ms | 111,9 ms | 0,943 | 0,885 à 0,982 |
| Premier jeton, à chaud | 11,00 s | 6,26 s | 0,569 | 0,566 à 0,580 |
| Secondes par jeton, réponse entière | 0,442 | 0,264 | 0,598 | 0,594 à 0,607 |
| Lecture du prompt (jetons/s) | 16,1 | 28,3 | 1,759 | 1,725 à 1,770 |
| Jetons utiles par seconde | 2,26 | 3,78 | 1,673 | 1,647 à 1,685 |

Verdict : `inconclusive`, malgré ces rapports. Le protocole ne donne `adopt` que si les deux bras écrivent toujours les mêmes jetons.
Or aucun ne le fait ici, **pas même celui à 64 lignes** : avec une partie des experts sur la carte, celui qui calcule un expert change
les derniers bits ([ADR 0035](../adr/0035-generation-gloutonne-et-etat-du-cache-d-experts.md)). Aucun garde-fou n'est franchi.

### Ministral 8B (dense, BF16)

| Métrique | 64 lignes | 1 ligne | Rapport | Intervalle à 95 % |
|---|---:|---:|---:|---|
| Écart entre jetons, p50 (principale) | 97,5 ms | 47,0 ms | 0,481 | 0,463 à 0,492 |
| Écart entre jetons, p95 | 102,1 ms | 50,8 ms | 0,495 | 0,465 à 0,512 |
| Premier jeton, à chaud | 11,97 s | 4,93 s | 0,414 | 0,402 à 0,424 |
| Secondes par jeton, réponse entière | 0,468 | 0,201 | 0,425 | 0,414 à 0,434 |
| Lecture du prompt (jetons/s) | 14,4 | 34,9 | 2,415 | 2,359 à 2,486 |
| Jetons utiles par seconde | 2,13 | 4,98 | 2,353 | 2,305 à 2,417 |

Verdict : `adopt`. Les deux bras écrivent les mêmes jetons, à chaque course.

## Ce qui n'est pas mesuré

- Les cartes intégrées, celles d'autres marques, et les AMD dédiées d'autres familles que RDNA 4 : ces dernières prennent une ligne
  sans l'avoir essayée.
- Le pilote AMD de Windows.
- Des horloges fixées, l'énergie et la température.

## Refaire ces mesures

```
localmind --benchmark mistralai/Ministral-8B-Instruct-2410 --level quick --rows-per-group 64 --against rowsPerGroup=1
localmind --benchmark mistralai/NemoChonk-Nano-95B-A7B-Preview --level quick --rows-per-group 64 --against rowsPerGroup=1
```
