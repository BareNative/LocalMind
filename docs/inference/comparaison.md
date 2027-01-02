# Comparer des moteurs entre eux

[Architecture](README.md) · [Protocole de mesure](mesures.md) · [Marges de qualité](qualite.md)

Le [protocole apparié](mesures.md) compare deux réglages d'un même LocalMind, de l'intérieur. Pour comparer LocalMind à un autre moteur, ou deux versions
de LocalMind, il ne reste que ce qu'un client voit : l'API d'OpenAI, que tous servent. `tools/bench/engine_pairs.py` tourne sous Linux, ne demande que Python et n'a
aucun moteur dans son code : un bras est une commande dans un fichier. La CI l'essaie sur des serveurs factices ; aucun moteur externe n'est nécessaire
pour construire ou tester LocalMind.

```sh
python3 tools/bench/engine_pairs.py run bras.json --out brut.json
python3 tools/bench/engine_pairs.py summary brut.json --reference vulkan --candidate hip --quality verdict.json --quality-by build/localmind
```

## Les bras

```json
{"arms": [{
    "name": "vulkan", "port": 9111,
    "command": ["build/localmind", "--headless", "--port", "9111", "--model", "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                "--vram", "26", "--expert-ram", "26", "--device-api", "vulkan"],
    "environment": {"XDG_DATA_HOME": "donnees-vulkan"},
    "settings": {"vramGiB": 26, "expertRamGiB": 26, "deviceApi": "vulkan"},
    "checkpoint": {"repository": "mistralai/NemoChonk-Nano-95B-A7B-Preview", "revision": "…"},
    "revision": "…", "weights": "…", "precision": "…", "driver": "…"
}]}
```

Chaque bras a son dossier de données : le profil d'experts de l'un ne sert pas l'autre. `ready` dit comment savoir que le modèle est chargé, quand
`/v1/models` ne suffit pas. L'empreinte de l'exécutable et la machine sont écrites dans le fichier brut.

## Le déroulement

1. Une carte ne tient qu'un modèle : un tour démarre chaque serveur, l'interroge et l'arrête. **L'ordre s'inverse à chaque tour.** Dix tours font dix paires.
2. Le chargement et la première réponse sont notés à part (`cold`).
3. Une question courte, puis une moitié de texte de chaque longueur, non mesurées, préparent les noyaux et la mémoire.
4. Chaque prompt du [travail figé](qualite.md#le-travail) est demandé une fois, à température 0, 256 jetons au plus, juste après une question courte sans rapport.

**Aucun préfixe réutilisé.** Le serveur dit combien de jetons il avait gardés (`usage.prompt_tokens_details.cached_tokens`) : autre chose que zéro est un échec de la
mesure. S'il ne le dit pas aussi, à moins que le bras n'explique dans `noPrefixReuse` comment on le sait. Un nombre de jetons lus différent de celui du travail
est un échec : ce ne serait pas le même prompt.
Les modèles denses de LocalMind gardent le début commun du format de conversation : leurs requêtes sont donc refusées, pas mesurées. Cet outil compare des serveurs de Mistral 5 Nano.

## Les figures

| Figure | Définition |
|---|---|
| `promptTokensPerSecond` | jetons du prompt divisés par le délai du premier jeton : il est compté avec la lecture |
| `tokensPerSecond` | jetons **après** le premier, divisés par le temps du premier à la fin de la réponse |
| `gapP50Seconds`, `gapP95Seconds`, `gapP99Seconds` | écarts entre deux morceaux de texte reçus |
| `piecesPerToken`, `burstShare` | morceaux reçus par jeton, et part des écarts sous 1 ms : au-delà de 10 %, un drafter livre ses jetons par rafales, et le 95e centile ne sert plus de garde-fou |
| `peakRamBytes`, `peakVramBytes` | échantillonnés toutes les 500 ms ; la VRAM est celle de la carte, autres programmes compris (`vramBytesBefore`) |

Pour chaque prompt : la médiane de chaque bras, la médiane des rapports des paires et son intervalle à 95 % (rééchantillonnage, 10 000 tirages, graine fixe).

## Quand un moteur gagne

Pour **chaque** prompt, donc à chaque longueur et pour chaque famille de texte :

- dix paires, et la borne basse de l'intervalle au-dessus de 1, en lecture **et** en génération ;
- le premier jeton, et le 95e centile des écarts sans drafter, à moins de 5 % de plus que la référence ;
- autant de jetons générés des deux côtés ;
- le verdict `pass` de la qualité, pour ces réglages et ces poids (`settings`, `checkpoint`) et avec l'exécutable mesuré : [aussi bon que Strata](qualite.md#aussi-bon-que-strata), ou les [marges](qualite.md) entre deux réglages de LocalMind (alors `--quality-by` donne l'exécutable) ;
- des morceaux assez fins pour que les écarts entre jetons se voient (plus de 0,9 par jeton) ;
- tous les prompts du travail figé : une partie ne suffit pas ;
- aucun échec.

Sinon `summary` dit tout ce qui manque. Un gain avec d'autres réponses est annoncé comme tel (`win, with other answers`).

Les **cibles absolues** du ticket #433 sont données à part, atteintes ou non : 1 000, 1 400 et 1 600 jetons/s en lecture, 60, 90 et 100 en génération.

## Résultats du 31 décembre 2026

Même poste et même protocole que la veille, `b99b43d` (ce que `develop` contient depuis la pull request #560), réglages par défaut : depuis l'[ADR 0175](../adr/0175-arrondir-sur-six-bits-par-defaut.md), les matrices BF16 du tronc sont arrondies sur six bits. Strata est
toujours en 0.2.38, avec son drafter. **Dix tours par bras**, aucun échec, 256 jetons à chaque fois, 20 s de repos avant les mesures. Médianes ; entre crochets, l'intervalle à 95 % du rapport des paires.

| Prompt | Lecture (jetons/s), Strata → LocalMind | Rapport | Génération (jetons/s) | Rapport | Premier jeton | Écarts p50 / p95 / p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `french-short` | 979,0 → 1 593,0 | 1,63 [1,59 ; 1,72] | 85,0 → 108,7 | 1,28 [1,27 ; 1,29] | 2,12 → 1,30 s | 0,1 / 32,7 / 40,9 → 0,3 / 23,1 / 40,2 |
| `french-long` | 1 199,9 → 2 071,7 | 1,73 [1,69 ; 1,74] | 75,2 → 96,5 | 1,29 [1,25 ; 1,29] | 9,53 → 5,52 s | 17,5 / 33,7 / 38,3 → 13,4 / 24,5 / 45,3 |
| `prose-short` | 1 074,3 → 1 827,9 | 1,69 [1,66 ; 1,78] | 80,6 → 97,3 | 1,20 [1,20 ; 1,22] | 1,93 → 1,14 s | 17,9 / 27,7 / 34,8 → 13,4 / 22,8 / 31,0 |
| `prose-long` | 1 212,4 → 2 058,7 | 1,70 [1,68 ; 1,73] | 85,5 → 98,7 | 1,16 [1,14 ; 1,18] | 9,43 → 5,56 s | 16,6 / 27,6 / 38,7 → 13,6 / 22,0 / 25,1 |
| `code-short` | 1 007,5 → 1 851,8 | 1,84 [1,82 ; 1,85] | 79,8 → 93,3 | 1,17 [1,16 ; 1,18] | 2,06 → 1,12 s | 17,8 / 29,8 / 38,7 → 13,4 / 27,5 / 42,7 |
| `code-long` | 1 188,9 → 2 066,1 | 1,74 [1,72 ; 1,75] | 78,3 → 94,8 | 1,21 [1,19 ; 1,24] | 9,62 → 5,54 s | 16,7 / 30,5 / 42,2 → 13,3 / 27,4 / 44,7 |

| Bras | Chargement (médiane) | Première réponse, juste après | Pic de RAM | Pic de VRAM, autres programmes compris |
|---|---:|---:|---:|---:|
| LocalMind | 8,0 s | 5,9 s | 13,0 Go, sans l'arène | 33,3 Go |
| Strata | 59,3 s | 1,7 s | 47,4 Go | 31,1 Go |

- **LocalMind lit 1,6 à 1,8 fois plus vite et génère 1,16 à 1,29 fois plus vite, sur les six prompts.** Aucun intervalle ne contient 1, `prose-long` compris, qui était à égalité la veille.
- **Ce n'est pas encore une victoire au sens de cette page** : il manque l'accord de la qualité pour l'exécutable mesuré. Les réponses avec ces six bits [tiennent dans les marges](qualite.md#avec-le-tronc-sur-six-bits-31-décembre-2026), mais le juge était la carte et non le processeur.
- **La première réponse après le chargement attend plus longtemps** : les experts sont encore sur le disque. Du lancement à cette réponse, il faut 14 s à LocalMind et 61 à Strata. Depuis, les ADR [0180](../adr/0180-remplir-l-arene-a-la-vitesse-de-la-memoire.md) et [0184](../adr/0184-lire-d-abord-ce-que-les-passes-attendent.md) ont raccourci cette attente, d'une à deux secondes, et cette réponse ; Strata garde l'avantage sur ce seul délai.
- **Le pic de RAM de LocalMind ne compte pas l'arène des experts**, environ 43 Go que le pilote de la carte réserve en dehors du processus.
- `french-short`, premier texte demandé après le repos, se lit moins vite que la veille (1 958,4 jetons/s). Une version de midi, d'avant les six bits, donne le même temps ce soir-là : l'écart vient de l'état de la machine, sans que la cause soit établie.
- Les pauses les plus longues (p99) dépassent celles de Strata sur `french-long`, `code-short` et `code-long`.
- Cibles absolues : 1 600 jetons/s en lecture sont atteints sauf sur `french-short` ; 90 en génération partout ; 100 sur `french-short`.
- Les textes générés diffèrent entre les deux moteurs, et une seule machine a été mesurée.

Les données brutes sont dans [`donnees/comparaison-2026-12-31.json`](donnees/comparaison-2026-12-31.json), sans le texte des réponses ni les chemins du poste.

### Longs contextes

Hors protocole : une course par moteur et par texte, 256 jetons, l'une après l'autre et non en alternance, après un prompt court, sur deux textes français qui ne sont pas dans le travail figé.

| Prompt | Premier jeton, Strata → LocalMind | Génération (jetons/s) |
|---|---:|---:|
| 39 155 jetons | 35,9 → 19,6 s | 75,7 → 91,6 |
| 103 041 jetons | 73,3 → 56,8 s | 76,4 → 92,9 |

### Autres usages

Hors protocole, le soir du 31 décembre, avec la version de la pull request #569 : deux courses par moteur, chaque serveur seul sur la machine, température 0 sauf mention contraire. Les deux valeurs sont celles des deux courses.

| Délai avant le premier texte | Strata | LocalMind |
|---|---:|---:|
| Question de 21 à 26 jetons, médiane de dix | 0,17 ; 0,18 s | 0,18 ; 0,18 s |
| Prompt de 343 à 423 jetons, médiane de dix | 0,72 ; 0,76 s | 0,67 ; 0,67 s |
| Document de 11 400 jetons | 11,2 ; 11,4 s | 5,9 ; 5,9 s |
| Question suivante sur ce document | 2,9 ; 2,9 s | 0,1 ; 0,2 s |
| Même question refaite | 3,2 ; 3,2 s | 0,1 ; 0,1 s |
| Retour à cette conversation après une autre, dernière question changée | 9,9 ; 9,9 s | 0,2 ; 0,2 s |
| Même document, autre consigne à la fin | 2,9 ; 2,9 s | 1,8 ; 1,8 s |

| Débit | Strata | LocalMind |
|---|---:|---:|
| 300 jetons à température 0,7, deux prompts de 2 077 jetons | 56 à 57 jetons/s | 90 à 97 jetons/s |
| Une réponse de 2 000 jetons | 81 ; 82 jetons/s | 98 ; 98 jetons/s |
| Deux demandes simultanées, 200 jetons chacune, jusqu'à la fin des deux | 9,2 ; 9,2 s | 4,9 ; 4,9 s |
| Quatre demandes simultanées | 16,8 ; 16,9 s | 10,1 ; 10,2 s |

- **Sur une question très courte, les deux sont à égalité.** Ailleurs dans ces tableaux, LocalMind est devant.
- LocalMind repart de la fin du prompt précédent, ou d'un point intermédiaire ([ADR 0181](../adr/0181-reprendre-un-prompt-en-son-milieu.md)). Strata dit avoir repris 8 192 jetons quand il en reprend.
- Pour la question suivante, Strata relit aussi sa réponse d'avant, environ 200 jetons. Celle de LocalMind n'était que du raisonnement, que le format du dialogue retire : il en avait donc moins à lire.
- Aucun des deux ne calculait plusieurs demandes ensemble dans ces essais. LocalMind le fait depuis ([ADR 0199](../adr/0199-repondre-a-plusieurs-demandes-a-la-fois.md)) : voir ci-dessous.
- Les pauses les plus longues (p99, 400 jetons) sont proches : 35 à 47 ms pour LocalMind, 37 à 52 pour Strata. Strata reste devant sur `french-long`, 37 et 38 ms contre 45 et 47.

### Version 0.7, 2 janvier 2027

Hors protocole : sans intervalle de confiance ni comparaison de la qualité. Le programme Linux publié de la version 0.7, avec ses réglages par défaut, face à Strata 0.2.38 avec son drafter, sur la machine du 31 décembre.
« Copies » est la même version avec `RADV_EXPERIMENTAL=transfer_queue`, qui ouvre les moteurs de copie de la carte. Médianes.

**Demandes envoyées ensemble** : environ 2 000 jetons lus et 200 écrits par demande, textes jamais lus, moteurs alternés (Strata, LocalMind, LocalMind, Strata). Quatre mesures par case, deux pour « Copies ».

| Jusqu'à la fin de toutes les réponses | Strata | LocalMind | LocalMind, copies |
|---|---:|---:|---:|
| Une demande | 4,64 s | 3,24 s | 3,11 s |
| Deux demandes | 9,26 s | 5,93 s | 5,40 s |
| Quatre demandes | 18,8 s | 10,2 s | 9,1 s |

| Débit total, lecture comprise (jetons/s) | Strata | LocalMind | LocalMind, copies |
|---|---:|---:|---:|
| Une demande | 43 | 62 | 64 |
| Deux demandes | 43 | 67 | 74 |
| Quatre demandes | 43 | 79 | 88 |

À quatre demandes, les mesures de Strata vont de 17,9 à 20,1 s.

**Une demande à la fois**, selon la longueur du prompt :

| Prompt | | Strata | LocalMind | LocalMind, copies |
|---|---|---:|---:|---:|
| 70 jetons | premier jeton | 0,43 s | 0,38 s | 0,37 s |
| | génération | 81 jetons/s | 112 jetons/s | 113 jetons/s |
| 2 141 jetons | premier jeton | 2,00 s | 1,36 s | 1,21 s |
| | génération | 74 jetons/s | 103 jetons/s | 102 jetons/s |
| 11 806 jetons | premier jeton | 9,95 s | 5,93 s | 5,73 s |
| | génération | 71 jetons/s | 106 jetons/s | 100 jetons/s |

### Plusieurs demandes à la fois, 1er janvier 2027

Hors protocole. Des réponses de 200 jetons à température 0. Chaque prompt commence par un nombre neuf, pour qu'aucun moteur ne reprenne une lecture passée. Les trois premiers ont
2 086 jetons, le quatrième 34. Quatre courses pour Strata sur deux serveurs, deux pour LocalMind sur un seul, lancé plus tard dans la soirée et non en alternance.

| Jusqu'à la fin de toutes les réponses | Strata | LocalMind |
|---|---:|---:|
| Une demande | 4,2 à 4,7 s | 3,0 ; 3,1 s |
| Deux demandes simultanées | 8,9 à 9,1 s | 5,4 ; 5,5 s |
| Quatre demandes simultanées | 15,9 à 16,7 s | 8,7 ; 9,0 s |

- La plus longue attente du premier texte, à quatre demandes, est de 13,7 à 14,5 s pour Strata et de 4,8 à 5,2 s pour LocalMind.
- Ces durées ne se comparent pas à celles du 31 décembre : les prompts avaient alors déjà été lus, et LocalMind en reprenait une partie.
- Ici, LocalMind passe une bonne part du temps à lire les prompts, l'un après l'autre. Sur des prompts courts, l'écart entre une demande et plusieurs est plus grand
  ([mesures](../adr/0199-repondre-a-plusieurs-demandes-a-la-fois.md#mesures)).

## Résultats du 30 décembre 2026

Même poste, Mesa 26.2.4, `develop` à `6ebd4f4`, réglages par défaut, avec les files de copie de la carte (`RADV_EXPERIMENTAL=transfer_queue`). Strata est toujours en 0.2.38, avec son drafter. **Dix tours par bras**, aucun échec, 256 jetons à chaque
fois, version 2 du travail (les six prompts sont ceux de la version 1). Chaque serveur est laissé 20 s en repos avant les mesures. Médianes ; entre crochets, l'intervalle à 95 % du rapport des paires.

| Prompt | Lecture (jetons/s), Strata → LocalMind | Rapport | Génération (jetons/s) | Rapport | Premier jeton | Écarts p50 / p95 / p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `french-short` | 1 051,0 → 1 958,4 | 1,87 [1,74 ; 1,90] | 85,4 → 90,6 | 1,06 [1,05 ; 1,08] | 1,98 → 1,06 s | 0,1 / 33,7 / 40,6 → 14,8 / 27,6 / 46,4 |
| `french-long` | 1 164,4 → 2 064,5 | 1,77 [1,74 ; 1,78] | 73,1 → 98,4 | 1,34 [1,31 ; 1,36] | 9,82 → 5,54 s | 18,1 / 33,7 / 40,3 → 0,2 / 27,9 / 57,6 |
| `prose-short` | 1 052,9 → 1 925,4 | 1,82 [1,81 ; 1,85] | 80,3 → 89,5 | 1,11 [1,08 ; 1,12] | 1,97 → 1,08 s | 18,0 / 29,3 / 39,8 → 15,1 / 25,1 / 32,5 |
| `prose-long` | 1 174,1 → 2 084,1 | 1,78 [1,76 ; 1,79] | 83,8 → 85,9 | 1,02 [**1,00** ; 1,03] | 9,74 → 5,49 s | 16,2 / 27,8 / 42,3 → 15,2 / 26,4 / 30,3 |
| `code-short` | 994,7 → 1 778,6 | 1,78 [1,76 ; 1,82] | 77,8 → 84,0 | 1,08 [1,06 ; 1,09] | 2,09 → 1,17 s | 18,3 / 30,7 / 40,1 → 14,6 / 30,9 / 43,1 |
| `code-long` | 1 154,2 → 2 069,5 | 1,80 [1,77 ; 1,80] | 75,2 → 97,3 | 1,28 [1,26 ; 1,29] | 9,91 → 5,53 s | 16,3 / 30,6 / 43,1 → 0,1 / 33,0 / 66,2 |

- **LocalMind lit 1,8 à 1,9 fois plus vite sur les six prompts, et génère plus vite sur cinq.** Sur `prose-long`, les deux génèrent à égalité : l'intervalle n'exclut pas 1.
- **Ce n'est pas une victoire au sens de cette page**, pour deux raisons : cette égalité, et la qualité, jugée [par la carte et non par le processeur](qualite.md#avec-les-réglages-par-défaut-30-décembre-2026).
- Les pauses les plus longues (p99) dépassent celles de Strata sur quatre prompts, surtout `french-long` et `code-long`. Sur ces deux-là, elles [livrent près de huit jetons d'un coup](#ce-que-livre-chaque-passe).
- Les textes générés diffèrent entre les deux moteurs. Quand la prédiction multi-jetons réussit souvent, la génération va plus vite : une part de l'écart vient donc du texte, pas du seul moteur.
- Cibles absolues : 1 600 jetons/s en lecture sont atteints partout ; 90 en génération sur `french-short`, `french-long` et `code-long` ; 100 nulle part.
- Une seule machine a été mesurée. Un garde-fou arrêtait chaque serveur au-delà d'une limite de mémoire ; il n'a pas servi.

Les données brutes sont dans [`donnees/comparaison-2026-12-30.json`](donnees/comparaison-2026-12-30.json), sans le texte des réponses ni les chemins du poste.

### Ce que livre chaque passe

Calculé sur les mêmes courses. Une passe est ici un groupe de morceaux de texte reçus à moins de 1 ms l'un de l'autre ; les nombres de jetons sont donc ceux des morceaux.

| Prompt | Durée moyenne d'une passe (ms), Strata → LocalMind | Jetons par passe | Pauses de plus de 45 ms par réponse | Jetons livrés après une telle pause |
|---|---:|---:|---:|---:|
| `french-short` | 25,4 → 21,0 | 2,15 → 1,88 | 2,1 → 3,1 | 4,5 → 5,9 |
| `french-long` | 25,2 → 21,4 | 1,85 → 2,09 | 1,2 → 5,2 | 3,5 → 7,8 |
| `prose-short` | 23,1 → 19,0 | 1,86 → 1,68 | 1,2 → 0 | 5,0 → aucun |
| `prose-long` | 24,6 → 19,2 | 1,93 → 1,62 | 2,3 → 0 | 5,0 → aucun |
| `code-short` | 23,3 → 21,5 | 1,80 → 1,76 | 1,4 → 2,8 | 4,5 → 2,1 |
| `code-long` | 23,8 → 23,8 | 1,80 → 2,29 | 2,4 → 7,0 | 7,1 → 7,7 |

- **Sur les longs textes, les longues pauses de LocalMind sont des passes de sept jetons repris** ([ADR 0147](../adr/0147-reprendre-sept-jetons-apres-un-long-passage.md)) : le débit y gagne. Sur `code-short`, elles ne livrent que deux jetons : ce sont de vraies pauses.
- **L'égalité sur `prose-long` vient du nombre de jetons par passe**, pas de leur durée. Les textes générés diffèrent : une part de cet écart peut venir d'eux.
- **Proposer plus de jetons n'y change rien.** Juger dès 40 % et continuer dès 75 %, au lieu de 50 % et 90 % ([ADR 0148](../adr/0148-juger-une-proposition-a-une-chance-sur-deux.md)), essayé deux à cinq fois par texte avec les mêmes réponses, donne environ 5 % de plus sur `code-short`, 2 % de moins sur `code-long`, et moins de 3 % d'écart ailleurs. Les seuils restent. Il faudrait rendre moins cher chaque jeton de plus dans une passe : de un à trois jetons, elle passe d'environ 17 à 25 ms.

## Résultats du 26 décembre 2026

Radeon AI PRO R9700 (32 Gio), Ryzen 9 3900X, 92 Gio de RAM, Linux 7.0, Mesa 26.2.4, HIP 7.1.52801. Mistral 5 Nano ; LocalMind a 26 Gio de VRAM pour les poids et une arène de 26 Gio. **Dix tours par bras, le
26 décembre 2026**, aucun échec, aucun préfixe réutilisé, 256 jetons générés à chaque fois. Médianes ; entre crochets, l'intervalle à 95 % du rapport des paires.

**Aucun chemin de LocalMind n'est déclaré gagnant** : HIP gagne sur l'ancien HIP, mais reste derrière Vulkan, et tous deux loin derrière Strata.

### HIP, avant et après les produits groupés

Avant : le moteur de `develop` à `bd575d5`. Après : #427 et #430 réunis (branche de #438).

| Prompt | Lecture (jetons/s) | Rapport | Génération (jetons/s) | Rapport | Premier jeton | Écarts p50 / p95 / p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `french-short` | 48,7 → 86,6 | 1,79 [1,72 ; 1,93] | 21,5 → 23,7 | 1,12 [1,11 ; 1,22] | 42,7 → 24,0 s | 46,6 / 51,8 / 54,9 → 40,7 / 51,6 / 69,2 |
| `prose-short` | 47,0 → 87,1 | 1,87 [1,78 ; 1,98] | 21,5 → 25,2 | 1,16 [1,12 ; 1,22] | 44,2 → 23,8 s | 46,4 / 50,9 / 54,1 → 39,0 / 45,3 / 50,2 |
| `code-short` | 42,2 → 87,3 | 2,09 [1,92 ; 2,40] | 21,3 → 24,9 | 1,17 [1,16 ; 1,39] | 49,3 → 23,8 s | 46,3 / 51,7 / 57,0 → 39,6 / 46,0 / 49,4 |

Les bornes basses dépassent 1 dans les deux phases. Ce n'est pas une victoire au sens de cette page : HIP n'a pas le [feu vert de la qualité](qualite.md), et les prompts longs n'ont pas été mesurés avec l'ancien
HIP, pour ne pas y passer des heures de plus. L'ancien HIP donnait un texte différent à chacun des dix tours ; le nouveau donne toujours le même.

### Vulkan contre HIP

Vulkan est le moteur de `develop` à `bd575d5`, HIP celui d'après.

| Prompt | Lecture (jetons/s) | Rapport | Génération (jetons/s) | Rapport | Premier jeton | Écarts p50 / p95 / p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `french-short` | 123,1 → 89,4 | 0,70 [0,66 ; 0,74] | 30,8 → 24,2 | 0,79 [0,78 ; 0,81] | 16,9 → 23,2 s | 32,3 / 37,7 / 40,2 → 40,7 / 47,6 / 50,8 |
| `french-long` | 101,7 → 74,1 | 0,72 [0,69 ; 0,75] | 29,4 → 23,9 | 0,79 [0,77 ; 0,83] | 112,5 → 154,3 s | 33,7 / 39,0 / 42,3 → 41,6 / 47,3 / 50,1 |
| `prose-short` | 126,1 → 88,8 | 0,71 [0,65 ; 0,80] | 29,1 → 23,3 | 0,82 [0,76 ; 0,85] | 16,5 → 23,4 s | 34,1 / 40,0 / 44,6 → 42,7 / 48,3 / 51,7 |
| `prose-long` | 100,7 → 75,5 | 0,74 [0,68 ; 0,84] | 30,2 → 23,5 | 0,78 [0,75 ; 0,82] | 113,6 → 151,6 s | 32,6 / 39,1 / 42,8 → 42,4 / 46,9 / 51,1 |
| `code-short` | 125,0 → 89,5 | 0,72 [0,66 ; 0,76] | 27,4 → 22,7 | 0,81 [0,80 ; 0,85] | 16,6 → 23,2 s | 36,2 / 43,2 / 46,9 → 43,8 / 49,3 / 57,3 |
| `code-long` | 101,1 → 74,0 | 0,74 [0,70 ; 0,79] | 27,7 → 22,6 | 0,82 [0,79 ; 0,85] | 113,2 → 154,6 s | 35,6 / 42,4 / 47,2 → 43,8 / 50,7 / 55,3 |

HIP est plus lent partout, d'environ 28 % en lecture et 20 % en génération. **Vulkan reste le choix par défaut.**

### Strata, comparateur externe

Strata 0.2.38, HIP, avec son drafter. Le rapport est celui de LocalMind avec Vulkan, son meilleur chemin, sur Strata.

| Prompt | Lecture (jetons/s), Strata → Vulkan | Rapport | Génération (jetons/s) | Rapport | Premier jeton | Écarts p50 / p95 / p99 (ms), Strata |
|---|---:|---:|---:|---:|---:|---:|
| `french-short` | 1 057,9 → 123,1 | 0,12 [0,11 ; 0,13] | 83,9 → 30,8 | 0,37 [0,36 ; 0,38] | 2,0 → 16,9 s | 0,1 / 33,4 / 39,8 |
| `french-long` | 1 187,9 → 101,7 | 0,09 [0,08 ; 0,09] | 74,2 → 29,4 | 0,39 [0,38 ; 0,40] | 9,6 → 112,5 s | 16,9 / 33,1 / 40,8 |
| `prose-short` | 1 071,4 → 126,1 | 0,12 [0,11 ; 0,13] | 78,6 → 29,1 | 0,37 [0,35 ; 0,40] | 1,9 → 16,5 s | 17,7 / 30,4 / 45,6 |
| `prose-long` | 1 195,4 → 100,7 | 0,09 [0,08 ; 0,09] | 83,1 → 30,2 | 0,36 [0,35 ; 0,38] | 9,6 → 113,6 s | 16,4 / 27,9 / 41,9 |
| `code-short` | 998,6 → 125,0 | 0,13 [0,12 ; 0,13] | 79,1 → 27,4 | 0,36 [0,34 ; 0,37] | 2,1 → 16,6 s | 17,9 / 30,6 / 41,0 |
| `code-long` | 1 183,3 → 101,1 | 0,09 [0,08 ; 0,09] | 75,8 → 27,7 | 0,37 [0,35 ; 0,38] | 9,7 → 113,2 s | 16,6 / 32,0 / 43,1 |

Strata lit 8 à 12 fois plus vite et génère environ 2,7 fois plus vite. Ni son code, ni ses poids, ni son exécutable ne sont dans LocalMind. Il lit sa propre conversion du même modèle, dont la précision n'est
pas celle du checkpoint publié, et son drafter est actif, ce que ceux de LocalMind ne sont pas ici : l'écart est celui des deux programmes tels qu'on les lance, pas celui de leurs seuls noyaux. Sa justesse est comparée [à part](qualite.md#aussi-bon-que-strata).

### Cibles absolues

| Cible (lecture / génération) | LocalMind, Vulkan | LocalMind, HIP | Strata 0.2.38 |
|---|---|---|---|
| 1 000 / 60 | non atteinte | non atteinte | génération partout ; lecture sur cinq prompts, `code-short` à 998,6 |
| 1 400 / 90 | non atteinte | non atteinte | non atteinte |
| 1 600 / 100 | non atteinte | non atteinte | non atteinte |

### Chargement et mémoire

| Bras | Chargement (médiane) | Pic de RAM | Pic de VRAM, autres programmes compris |
|---|---:|---:|---:|
| Vulkan | 13,5 s | 10,6 Go | 34,0 Go |
| HIP avant | 8,1 s | 38,8 Go | 33,2 Go |
| HIP après | 23 à 27 s selon la série | 39,5 Go | 34,1 Go |
| Strata | 83,0 s | 47,4 Go | 34,1 Go |

### Limites

- Ces figures viennent d'un poste de travail en service : horloges non fixées, régulateur `powersave`, 1,7 à 2,6 Go de VRAM déjà pris. Les tours 4 à 6 sont plus lents pour presque tous les bras, et quelques requêtes de
  Strata sont très en dessous des autres (143 jetons/s en lecture, 15 en génération). Rien n'a été retiré ; les médianes et l'ordre alterné servent à cela.
- Un premier essai donnait 358 jetons/s en lecture à Strata. Il n'avait pas l'échauffement sur un long prompt que cette série a, ce qui explique probablement l'écart. Le journal de Strata confirme ici une lecture des 2 077
  jetons entiers, en 1,9 s.
- Le processeur n'est pas chronométré : il sert à la [qualité](qualite.md).

Les données brutes, sans le texte des réponses mais avec leur empreinte et chaque écart entre jetons, sont dans [`donnees/comparaison-2026-12-26-hip.json`](donnees/comparaison-2026-12-26-hip.json) et
[`donnees/comparaison-2026-12-26-moteurs.json`](donnees/comparaison-2026-12-26-moteurs.json) ; `engine_pairs.py summary` les relit et redonne ces tableaux.
