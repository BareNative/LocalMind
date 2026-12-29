# 0102. Lire les prompts par grands morceaux, chaque expert calculé une fois pour les jetons qui le demandent

- **Statut** : proposée
- **Date** : 2026-12-26
- **Tickets et PR liés** : #407, #403 ; s'appuie sur l'[ADR 0101](0101-calculer-les-experts-absents-sur-la-carte.md), remplace en partie
  l'[ADR 0091](0091-envoyer-les-experts-d-un-morceau-en-une-fois.md) quand la carte lit l'arène

## Contexte

Un prompt est lu par morceaux de 32 jetons, couche par couche. La carte y calcule les experts de son cache, une fois par jeton qui les
demande, et le processeur calcule les autres. Avec 26 Gio de Mistral 5 Nano sur la carte, les experts prennent plus de la moitié du temps.

Un expert absent coûte surtout son passage par le lien : 3,3 Mo, soit 146 µs. Plus il y a de jetons dans un morceau, plus ils sont nombreux
à se partager ce passage.

## Décision

- **Le noyau `grouped_expert.comp`** prend un expert et les jetons qui l'ont choisi, 16 à la fois, et décode chaque ligne des poids une
  fois pour tous. Une invocation calcule une ligne, là où `routed_expert.comp` partage les colonnes d'une ligne entre 64 invocations.
- **Les mêmes bits.** Il refait les termes et l'ordre des sommes de `routed_expert.comp`. Ce qu'un jeton reçoit ne dépend ni de ceux qui
  partagent son groupe, ni du morceau, ni de la mémoire où se trouve l'expert.
- **Les experts absents passent par une zone de transit en deux moitiés** de 16 experts : l'une est calculée pendant que l'autre se
  remplit. Ceux du cache sont calculés pendant la première copie.
- **Cette zone est réservée** (107 Mo, 32 experts sur plus de 6 000), et comptée dans le budget de la carte. Le ticket proposait de
  l'emprunter aux experts les moins demandés du cache : ce serait des échanges de plus à chaque prompt pour 0,5 % du cache.
- **512 jetons par morceau**, si la mémoire de travail a la place ; la moitié, le quart, sinon. Le réglage `promptChunk` vaut maintenant 0
  par défaut : le choix de LocalMind, 32 sur les autres chemins. Les mélangeurs et l'attention avancent toujours par 32 à l'intérieur.
- **Tous les prompts prennent ce chemin** quand la carte calcule les experts absents (ADR 0101), les courts aussi : voir les mesures. Un lien
  lent est écarté au chargement, par la mesure de l'ADR 0101 : si le lien perd pour les experts d'un seul jeton, il n'est pas pris.
- **Le cache change une fois par prompt**, avant le dernier jeton, d'après ce que le prompt entier a demandé : 256 experts au plus entrent, les plus
  demandés, à la place des moins demandés.
- **L'annulation est vue entre deux couches**, pas entre deux morceaux, qui durent des secondes. Le moteur garde l'état récurrent du
  début du morceau et y revient : la conversation n'est pas perdue. Les préfixes gardés et la copie d'avant le dernier jeton ne changent pas.

## Mesures

Radeon AI PRO R9700 (22,8 Go/s mesurés par le lien), Ryzen 9 3900X, Mistral 5 Nano, `--vram 26`, arène de 26 Gio, le même profil d'experts au départ
de chaque course.

**Vitesse de lecture**, en jetons/s, puis secondes passées dans les experts. Médianes de trois courses en ordre tournant pour les deux premiers prompts ;
pour le troisième, une course des deux premiers bras et deux du dernier :

| Jetons du prompt | Fichiers projetés (avant) | Arène, processeur | Arène, par groupes sur la carte | Gain sur « avant » |
|---|---|---|---|---|
| 522 | 72,1 (4,8 s) | 66,9 (5,4 s) | **122,6** (1,7 s) | × 1,70 |
| 1 949 | 74,4 (14,3 s) | 76,6 (15,0 s) | **117,5** (4,6 s) | × 1,58 |
| 12 122 | 86,6 (61,1 s) | 75,1 (76,6 s) | **110,7** (24,8 s) | × 1,28 |

Le chargement a choisi de lui-même la carte. Les courses d'un même bras écrivent toutes le même texte. La machine était moins rapide que
pendant les séries du bas (118 jetons/s contre 155 pour le même prompt) : seuls les chiffres d'un même tableau se comparent.
Le gain baisse avec la longueur parce que l'attention sparse grandit : 42 s sur 108 à 12 122 jetons.

**Prompts courts** (secondes passées dans les experts, une course) : le croisement attendu n'existe pas à partir de 16 jetons.

| Jetons du prompt | Par 32, processeur et cache | Par groupes, sur la carte |
|---|---|---|
| 16 | 0,30 – 0,32 | 0,21 |
| 35 | 0,60 – 0,97 | 0,34 – 0,40 |
| 57 | 0,78 | 0,45 |
| 90 | 1,07 | 0,55 |
| 143 | 1,54 | 0,65 |
| 274 | 2,27 | 0,85 |

**Taille des morceaux** (une course par ligne ; le texte est le même pour toutes les tailles d'un prompt) :

| Prompt | Morceau | Jetons/s | Secondes dans les experts |
|---|---|---|---|
| 1 949 | 32 | 88 | 14,2 |
| 1 949 | 512 | 155 | 4,0 |
| 1 949 | 2 048 | 164 | 3,0 |
| 12 122 | 512 | 112 | 24,1 |
| 12 122 | 2 048 | 108 | 19,4 |

À 2 048 jetons les experts vont plus vite, mais le reste du modèle ralentit d'autant sur le long prompt : 512 suffit, et prend quatre fois moins
de mémoire de travail.

**Le noyau**, hors du modèle (matrices de Nano, 512 jetons, µs par usage d'un expert de la carte, selon le nombre de jetons qui le demandent) :

| Usages par expert | Colonnes partagées, poids lus une fois | Une ligne par invocation |
|---|---|---|
| 6 | 7,6 | 5,8 |
| 12 | 6,6 | 2,7 |
| 64 | 5,4 | 1,25 |

Lire les poids une seule fois ne suffisait pas : la première version, qui gardait la répartition des colonnes, n'allait pas plus vite que le
produit jeton par jeton. Les matrices d'un expert n'ont que 24 blocs de colonnes, et 40 invocations sur 64 n'avaient rien à faire.

## Alternatives écartées

- **Lire les experts absents dans l'arène, sans copie**, comme en génération : avec ce noyau, 1 240 µs par expert contre 146 pour la copie. Chaque
  invocation lit une autre ligne, donc de petites lectures éparses par le lien.
- **Un seuil de longueur** au-dessous duquel garder l'ancien chemin : il perdait dès 16 jetons, et le texte aurait dépendu de la longueur.
- **Lire directement les prompts par 2 048** : pas de gain au total.

## Conséquences

- Le texte qui suit un prompt ne dépend plus ni de la taille des morceaux, ni de celle du cache, quand la carte calcule tout.
- L'ancien chemin reste celui des autres API, de l'arène absente, des experts en entiers et de la prédiction multi-jetons.
- Le tronc prend maintenant l'essentiel du temps d'un long prompt, l'attention sparse d'abord : c'est la suite à regarder.
- Seul RADV sur RDNA 4 a été mesuré.
