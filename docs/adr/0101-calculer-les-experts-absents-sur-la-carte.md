# 0101. Calculer sur la carte les experts qu'elle n'a pas, en les lisant dans l'arène

- **Statut** : proposée
- **Date** : 2026-12-26
- **Tickets et PR liés** : #405, #403 ; s'appuie sur l'[ADR 0100](0100-prendre-l-arene-des-experts-dans-la-memoire-du-pilote.md),
  complète l'[ADR 0080](0080-router-avant-le-melangeur-dans-le-programme-de-jeton.md)

## Contexte

Un programme de jeton s'arrête au premier routeur qui demande un expert absent du cache de la carte : l'hôte calcule cet expert, puis
soumet la suite. Avec Mistral 5 Nano et 26 Gio de carte, 100 jetons demandent 3 517 programmes, et la carte attend entre deux.

Deux voies évitent le calcul par le processeur. **Sur place** : le noyau des experts lit l'expert dans la mémoire de l'hôte, par le lien,
et le programme ne s'arrête pas. **Copier, puis calculer** : le programme s'arrête, les experts absents sont copiés dans la carte, et il
reprend au routeur.

## Décision

- **La carte calcule tous les experts d'un jeton quand l'arène est dans la mémoire du pilote** : la table du routeur désigne un
  emplacement du cache ou un emplacement de l'arène (`Device::hostSlot()`), et le même noyau lit l'un ou l'autre.
- **Un expert absent des deux mémoires arrête encore le programme** : il est lu du disque dans l'arène, puis le programme reprend au routeur. Le
  processeur n'en calcule aucun.
- **Les admissions se font après le jeton.** Un expert admis échange sa place avec celui dont il prend l'emplacement
  (`Device::exchangeExperts()`), pour que le cache et l'arène réunis n'en perdent aucun. La politique de `lm.expertcache` ne change pas.
- **Le chargement mesure et choisit.** Il compare le temps de deux experts lus par le lien à celui des mêmes calculés par le processeur, plus une
  soumission : deux, parce que c'est ce qui manque en moyenne à un arrêt de Nano. Un lien lent garde ainsi le chemin du processeur.
- Le réglage `missingExperts` (`--missing-experts auto|processor|link`) impose l'une des voies. Sans arène du pilote, ou avec une autre
  API que Vulkan, rien ne change.

## Mesures

Radeon AI PRO R9700 (22,8 Go/s mesurés par le lien), Ryzen 9 3900X, Mistral 5 Nano, `--vram 26`, le même profil d'experts au départ de chaque course.

**Les trois voies, sur les mêmes routes** (prompt de 78 jetons, 100 jetons écrits, quatre courses par bras en ordre tournant, médianes) :

| Mémoire des experts | Voie | Jetons/s | Écart p50 | Écart p95 | Programmes | Chargement |
|---|---|---|---|---|---|---|
| Fichiers projetés | processeur | 27,6 | 36,0 ms | 46,8 ms | 3 517 | 10,9 s |
| Fichiers projetés | copier | 24,7 | 39,9 ms | 55,6 ms | 1 951 | 7,7 s |
| Arène du pilote, 26 Gio | processeur | 26,5 | 37,5 ms | 48,5 ms | 3 517 | 19,6 s |
| Arène du pilote, 26 Gio | copier | 27,9 | 36,2 ms | 45,0 ms | 1 951 | 18,4 s |
| Arène du pilote, 26 Gio | **sur place** | **33,9** | **29,4 ms** | **35,6 ms** | **131** | 17,9 s |

Une course écrit 100 jetons : un programme par jeton, plus une trentaine d'arrêts pour lire le disque.

**Comparaison appariée** du processeur et de la lecture sur place (`--benchmark --fixed-routes --expert-ram 26`, 5 paires de 2 prompts) :

| | Processeur | Sur place | Rapport (intervalle) |
|---|---|---|---|
| Écart p50 entre deux jetons | 43,9 ms | 30,5 ms | 0,694 (0,684 – 0,704) |
| Écart p95 | 51,9 ms | 44,0 ms | 0,853 (0,816 – 0,864) |
| Premier jeton | 2,25 s | 2,23 s | 0,979 (0,970 – 0,995) |
| Programmes, prompts compris | 20 615 | 6 545 | |
| Carte inactive, prompts compris | 37,2 s sur 68,9 | 33,5 s sur 64,9 | |

L'outil rend le verdict `inconclusive`, non `adopt` : il le refuse dès que les textes diffèrent, et l'un des deux prompts diverge au
27<sup>e</sup> jeton. C'est attendu, puisque le processeur et la carte n'additionnent pas dans le même ordre ; c'est déjà ce qui sépare deux
états du cache sur le chemin du processeur (ADR 0035). La voie est adoptée sur le rapport, très en dessous du seuil de 0,95, et sur
le scénario qui montre les mêmes logits, bit pour bit, que ceux d'un cache qui tient tous les experts.

La carte reste inactive la moitié du temps dans cette mesure : la lecture des prompts y pèse beaucoup, et elle attend encore le processeur.

## Alternatives écartées

- **Copier, puis calculer** : essayé puis retiré du code. Le programme s'arrête toujours, et la copie coûte ce que le calcul du processeur
  coûtait : 11 % plus lent avec les fichiers projetés, 5 % plus rapide avec l'arène, là où la lecture sur place gagne 28 %.
- **Demander une arène par défaut** : elle verrouille 26 Gio de mémoire vive et allonge le chargement (ADR 0100). Le gain est là quand
  l'arène est demandée (`--expert-ram`) ; en faire le défaut est une autre décision.
- **Abandonner l'expert évincé au lieu de l'échanger** : il faudrait le relire du disque à sa prochaine demande, avec un arrêt.

## Conséquences

- Avec les experts tous calculés par la carte, **le texte ne dépend plus de la taille du cache** pendant la génération : le noyau et
  l'ordre de ses sommes sont les mêmes pour les deux mémoires. L'ADR 0035 reste vraie du chemin du processeur.
- L'arène doit tenir ce que le cache n'a pas : avec 26 Gio de carte et Nano, environ 26 Gio. Plus petite, elle marche, avec des arrêts.
- Un échange prend 0,39 ms sur la Radeon AI PRO R9700 : c'est environ un dixième du temps d'un jeton.
- Les prompts, lus par morceaux, demandent encore des experts au processeur (#407).
- Seul RADV sur RDNA 4 a été mesuré.
