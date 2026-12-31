# Marges de qualité

[Architecture](README.md) · [Protocole de mesure](mesures.md) · [ADR 0103](../adr/0103-des-marges-de-qualite-avant-les-mesures-de-vitesse.md)

Avant de comparer la vitesse de deux chemins, on regarde s'ils calculent la même chose, ou à combien près. C'est `lm.quality` qui le fait :

```sh
localmind --benchmark mistralai/NemoChonk-Nano-95B-A7B-Preview --vram 26 --expert-ram 26 \
    --device-api vulkan --against deviceApi=hip --quality tests/data/quality/workload.json > verdict.json
```

La configuration donnée est la référence ; `--against` en fait le candidat. Le programme rend 0 si le verdict est `pass`, 1 sinon.

## Le travail

`tests/data/quality/workload.json` est écrit une fois, par `tools/gen_quality_workload.py`, et un test vérifie ses jetons :

- **six prompts** : documentation en français, messages de commit en anglais, code C++ ; chacun à 2 077 et à 11 439 jetons, format de conversation compris ;
- **la suite de chaque texte** dans sa source, 128 jetons que le prompt ne contient pas ;
- **54 questions** à réponse courte, 18 par famille, dont 30 ajoutées par la version 2 ([ADR 0130](../adr/0130-ajouter-trente-questions-au-travail-fige.md)), dont la réponse se vérifie sans juge : la dernière ligne l'annonce, sans autre proposition derrière ;
- **le décodage** : température 0, 256 jetons par réponse, 1 024 par question avec un raisonnement `low` ;
- **la révision de référence** et **les marges**.

Les textes sont ceux du dépôt à la révision `bd575d5`. Changer un texte, une marge ou un réglage, c'est écrire une nouvelle `version`. Un fichier qui se dit d'une version sans en avoir tout le contenu est refusé, comme une version que LocalMind ne connaît pas : son empreinte s'ajoute dans `Quality.cppm`.

## Le déroulement

Les deux bras passent l'un après l'autre, chacun avec son chargement. Pour chaque prompt :

1. le bras répond (256 jetons au plus) ;
2. il répond encore, 64 jetons, en repartant de son point de reprise : ce doivent être les mêmes ;
3. il relit la réponse **de la référence** (ses 128 premiers jetons), un jeton à la fois, et ses logits sont comparés à ceux de la référence à chaque position ;
4. il relit de même la suite du texte, après un raisonnement vide qui n'est pas jugé.

Puis il répond aux questions.

## Ce qui est exigé

| Ce que les réglages changent | Politique | Exigence |
|---|---|---|
| Rien de l'arithmétique (réglages déclarés exacts) | `identical` | les bits de la référence à chaque position, et les mêmes réponses |
| Le drafter seul | `sameTokens` | les mêmes jetons : une proposition refusée ne doit rien laisser derrière elle |
| Le reste | `margins` | les marges du fichier |

Dans les deux premiers cas, chaque bras doit aussi redonner la même réponse depuis son point de reprise. Avec des marges, c'est exigé du candidat si la référence y
parvient.

## Ce qui est mesuré

| Champ | Contenu |
|---|---|
| `meanDivergence`, `p99Divergence`, `maxDivergence` | Kullback-Leibler de la référence au candidat, en nats par position |
| `sameChoice` | part des positions où les deux préfèrent le même jeton |
| `logitRms`, `logitMaxError` | écart des logits, chaque bras ramené à sa moyenne : une constante ajoutée à tous ne change rien |
| `lossIncrease` | hausse de la perte sur la suite des textes : ce qui dit lequel des deux prédit le mieux |
| `drift` | divergence moyenne à 11 439 jetons, moins celle à 2 077 |
| `tasksLost`, `tasksWon` | questions que seul l'un des deux réussit |
| `restored` | la seconde réponse, depuis le point de reprise, est celle de la première |
| `divergences` | où chaque réponse quitte celle de la référence |
| `sameAnswers` | toutes les réponses du travail entier sont les mêmes : condition d'un `adopt` du [protocole](mesures.md#verdict) |

Un logit qui n'est pas un nombre donne une divergence infinie, donc un échec. `failures` donne chaque marge dépassée, `excluded` ce qui n'a pas été mesuré, y compris ce qui manque au fichier. Une
partie du travail (`--only`, `--no-tasks`) ou une course arrêtée donne au mieux `incomplete`, jamais `pass`.

## Résultats

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, `--vram 26 --expert-ram 26`, 26 et 27 décembre 2026. La référence est Vulkan à `bd575d5`.

### Prompts de 2 077 jetons, sans les questions

| Candidat | Politique | Mêmes bits | Divergence moyenne | p99 | Même choix | Hausse de la perte | Ce qui échoue |
|---|---|---:|---:|---:|---:|---:|---|
| `promptChunk=32` | `identical` | 768 / 768 | 0 | 0 | 100 % | 0 | rien |
| `deviceApi=hip`, à `bd575d5` | `margins` | 0 / 768 | 0,0185 | 0,219 | 94,4 % | −0,011 | divergence moyenne, 99e centile, même choix, point de reprise |

Par texte, pour HIP :

| Prompt | Sur la réponse de la référence | Sur la suite de la source | Perte sur la source, Vulkan puis HIP |
|---|---:|---:|---:|
| `french-short` | 0,0077 | 0,0184 | 1,821 → 1,825 |
| `prose-short` | 0,0145 | 0,0406 | 3,050 → 3,004 |
| `code-short` | 0,0179 | 0,0120 | 1,523 → 1,532 |

Une comparaison partielle n'a jamais de verdict `pass` : la première ligne est `incomplete`, sans rien qui échoue. À `bd575d5`, HIP ne calcule pas deux fois la même chose : un essai précédent lui donnait une divergence de
0,0139, un 99e centile de 0,114 et une perte en hausse de 0,015, donc d'autres marges dépassées.

Les marges n'ont pas été relevées après ces chiffres : voir l'[ADR 0103](../adr/0103-des-marges-de-qualite-avant-les-mesures-de-vitesse.md). HIP n'a donc pas, dans cet état, le
feu vert qu'un gain de vitesse demanderait.

### Le travail entier, avec les experts de l'hôte calculés sur HIP

HIP lit ici les prompts par grands morceaux et calcule lui-même les experts que la carte n'a pas (#430). Ce binaire vient d'une branche au-dessus de celle de ce document. 1 536 positions, les deux longueurs et les
24 questions ; verdict : **`fail`**.

| Marge | Mesuré | Permis | |
|---|---:|---:|---|
| Divergence moyenne | 0,0181 | 0,01 | **dépassée** |
| 99e centile | 0,171 | 0,2 | tenue |
| Même choix | 94,2 % | 97 % | **dépassée** |
| Hausse de la perte sur les textes de la source | −0,0035 | 0,01 | tenue |
| Hausse de la divergence avec la longueur | −0,0037 | 0,01 | tenue |
| Questions perdues, moins les gagnées | −1 (22 justes, puis 23) | 1 | tenue |

| Prompt | Sur la réponse de la référence | Sur la suite de la source | Perte sur la source, Vulkan puis HIP |
|---|---:|---:|---:|
| `french-short` | 0,0063 | 0,0181 | 1,821 → 1,855 |
| `french-long` | 0,0120 | 0,0211 | 2,390 → 2,422 |
| `prose-short` | 0,0159 | 0,0516 | 3,050 → 2,995 |
| `prose-long` | 0,0197 | 0,0174 | 3,399 → 3,361 |
| `code-short` | 0,0164 | 0,0115 | 1,523 → 1,534 |
| `code-long` | 0,0100 | 0,0173 | 0,913 → 0,907 |

Les deux bras redonnent la même réponse depuis leur point de reprise, ce que HIP ne faisait pas avant. Les six réponses quittent celles de Vulkan, entre le 7e et le 124e jeton. Rien ici ne montre une perte de
qualité : la perte sur des textes que personne n'a choisis ne monte pas. Mais deux marges sont dépassées, et ce chemin n'a pas le feu vert.

### Le drafter, sur Vulkan

`--mtp off` contre `--mtp on`, sur les trois prompts courts, sans les questions. Le drafter seul change, donc les mêmes jetons sont exigés ; verdict : **`fail`**.

- **Quand on lui impose les jetons, le moteur calcule la même chose** : les logits des 768 positions sont identiques, bit pour bit.
- **Quand il répond seul, il ne donne pas les mêmes réponses** : elles quittent celles de la référence aux jetons 29 (`french-short`), 30 (`prose-short`) et 16 (`code-short`). Il a proposé 454 jetons, dont 312 acceptés.
- **Il ne redonne pas non plus sa propre réponse** depuis son point de reprise, ce que la référence fait.

L'écart n'apparaît donc que lorsque des jetons sont vérifiés ensemble, ce que les positions imposées, lues une à une, ne montrent pas. Sa cause n'est pas établie. Elle est antérieure à ce travail : le moteur mesuré est celui de `develop` à `bd575d5`.

### Le processeur contre Vulkan

Le processeur est la référence de l'arithmétique ([ADR 0004](../adr/0004-chemin-de-reference-et-egalite-binaire.md)). Il l'est ici sur les trois prompts courts, sans les questions, avec Vulkan pour candidat ; verdict : **`fail`**.

| Mesure | Vulkan contre le processeur | HIP contre Vulkan (travail entier) | Permis |
|---|---:|---:|---:|
| Divergence moyenne | **0,0192** | **0,0181** | 0,01 |
| 99e centile | 0,156 | 0,171 | 0,2 |
| Même choix | **93,9 %** | **94,2 %** | 97 % |
| Hausse de la perte sur les textes de la source | 0,0010 | −0,0035 | 0,01 |

Vulkan, le chemin par défaut des cartes, s'écarte donc du processeur autant que HIP s'écarte de Vulkan, et ne tiendrait pas non plus ces marges. Deux lectures sont possibles : les marges sont plus étroites que
l'écart entre deux arithmétiques également justes, ou les deux chemins de la carte perdent un peu. La perte sur les textes de la source, qui ne bouge presque pas, va dans le sens de la première, sans la prouver.
Les marges restent celles d'avant les essais ; les changer demanderait une nouvelle version du travail et ses propres raisons.

## Aussi bon que Strata

Un autre moteur ne donne pas ses logits. On compare donc ses **choix** : le chemin du processeur, que personne ne mesure ici, relit la réponse gloutonne de chaque moteur, jeton par jeton. Le **regret** est, à chaque position, la
log-probabilité du jeton que le juge préfère moins celle du jeton choisi : zéro quand ils sont d'accord. Les marges et leurs raisons sont dans l'[ADR 0106](../adr/0106-aussi-bon-que-strata.md) ; elles ont été écrites avant ces résultats.

```sh
python3 tools/bench/engine_pairs.py answers bras.json --out reponses.json
localmind --benchmark mistralai/NemoChonk-Nano-95B-A7B-Preview --device cpu --mtp off \
    --quality tests/data/quality/workload.json --judge reponses.json > juge.json
python3 tools/bench/engine_pairs.py quality juge.json --reference strata --candidate vulkan > verdict.json
```

Une réponse de chaque moteur aux six prompts et aux 24 questions, 27 décembre 2026, moteur de `develop` à `dd92ca0`, Strata 0.2.38 avec son drafter. Entre crochets, l'intervalle à 95 % de l'écart avec Strata.

| | Strata | Vulkan | HIP | Permis |
|---|---:|---:|---:|---:|
| Regret moyen (nat par jeton) | 0,00757 | 0,00646 | 0,00710 | |
| Écart avec Strata | | −0,0011 [−0,0036 ; 0,0012] | −0,0005 [−0,0033 ; **0,0021**] | 0,002 |
| Jetons que le juge aurait choisis | 97,2 % | 97,1 % | 96,8 % | |
| Écart avec Strata, en points | | −0,05 [−0,53 ; 0,43] | −0,40 [−0,95 ; 0,15] | −1 |
| Questions justes, sur 24 | 22 | 22 | 23 | 1 de moins |
| **Verdict** | | **`pass`** | **`undecided`** | |

- **Vulkan est aussi juste que Strata**, à ces marges.
- **HIP n'est pas départagé.** Rien ne le montre moins bon : son regret moyen est plus bas que celui de Strata. Mais le haut de l'intervalle, 0,00208, dépasse la marge. Trente textes ne suffisent pas pour conclure, et la marge reste.
- Sur `french-6`, HIP raisonne jusqu'à la limite de 1 024 jetons sans répondre. Les deux autres moteurs y donnent une réponse fausse.
- Ce travail ne dit rien des autres genres de textes, et une seule réponse de Strata a été jugée par texte alors que les siennes varient d'un essai à l'autre.

Les chiffres de chaque texte sont dans [`donnees/justesse-2026-12-27.json`](donnees/justesse-2026-12-27.json).

### Avec les experts par matrices coopératives, 28 décembre 2026

Le prompt se lit maintenant avec les experts de l'[ADR 0128](../adr/0128-calculer-les-experts-d-un-prompt-par-les-matrices-cooperatives.md). Même travail, même juge, mêmes réponses de Strata ; seules celles de Vulkan sont nouvelles. Verdict : **`undecided`**.

- Le regret moyen est de 0,00687 contre 0,00757 pour Strata, écart −0,0007 [−0,0037 ; **0,0022**] : le haut de l'intervalle dépasse la marge de 0,002.
- Les deux autres mesures tiennent : 97,0 % de jetons que le juge aurait choisis (écart de −0,18 point, au pire −0,87), et 23 questions justes contre 22.
- `french-6`, où le moteur raisonne jusqu'à la limite sans répondre, fait à lui seul un quart du regret total.

Les chiffres sont dans [`donnees/justesse-2026-12-28.json`](donnees/justesse-2026-12-28.json).

Avec les 30 questions de la version 2 du travail ([ADR 0130](../adr/0130-ajouter-trente-questions-au-travail-fige.md)), posées aux deux mêmes moteurs et jugées de la même façon, le verdict sur les 60 textes est **`pass`** :

| | Strata | Vulkan, avec ces produits | Permis |
|---|---:|---:|---:|
| Regret moyen (nat par jeton) | 0,00706 | 0,00581 | |
| Écart avec Strata | | −0,0013 [−0,0035 ; 0,0009] | 0,002 |
| Jetons que le juge aurait choisis | 97,1 % | 97,3 % | |
| Écart avec Strata, en points | | +0,16 [−0,42 ; 0,76] | −1 |
| Questions justes, sur 54 | 51 | 53 | 1 de moins |

```sh
python3 tools/bench/engine_pairs.py answers bras.json --added --control premieres-reponses.json --out reponses.json
python3 tools/bench/engine_pairs.py quality juge.json --earlier docs/inference/donnees/justesse-2026-12-28.json --reference strata --candidate vulkan
```

Les chiffres sont dans [`donnees/justesse-2026-12-28-60-textes.json`](donnees/justesse-2026-12-28-60-textes.json). C'est un second examen, décidé après un premier verdict indécis : il laisse un peu plus de place au hasard qu'un seul.

### Avec les réglages par défaut, 30 décembre 2026

Depuis l'[ADR 0152](../adr/0152-arrondir-par-defaut-les-matrices-bf16-de-la-carte.md), les matrices BF16 de la carte sont arrondies par défaut, et la lecture des prompts a changé. Nouvelles réponses des deux moteurs aux 60 textes, `develop` à `6ebd4f4`, Strata 0.2.38. **Le juge est Vulkan
avec les poids d'origine (`--whole-trunk off`), pas le processeur**, qui demande des heures. Verdict de l'outil : **`undecided`**, pour cette seule raison.

| | Strata | LocalMind | Permis |
|---|---:|---:|---:|
| Regret moyen (nat par jeton) | 0,00786 | 0,00650 | |
| Écart avec Strata | | −0,0014 [−0,0035 ; 0,0008] | 0,002 |
| Jetons que le juge aurait choisis | 96,8 % | 97,2 % | |
| Écart avec Strata, en points | | +0,42 [−0,13 ; 0,97] | −1 |
| Questions justes, sur 54 | 51 | 53 | 1 de moins |

Les trois mesures tiennent dans les marges. Mais ce juge partage ses noyaux avec le moteur jugé : une erreur commune aux deux ne se verrait pas, et pourrait même favoriser LocalMind. Les questions justes, elles, ne dépendent pas du juge.

Les chiffres sont dans [`donnees/justesse-2026-12-30.json`](donnees/justesse-2026-12-30.json).

### Avec le tronc sur six bits, 31 décembre 2026

`--six-bit-trunk on` ([ADR 0173](../adr/0173-proposer-d-arrondir-sur-six-bits-les-matrices-bf16-de-la-carte.md)) arrondit davantage les mêmes matrices. Nouvelles réponses de LocalMind aux 60 textes, même juge ; les réponses et les notes de Strata sont celles de la veille. Verdict de l'outil : **`undecided`**, encore pour la seule raison du juge.

| | Strata | LocalMind, six bits | Permis |
|---|---:|---:|---:|
| Regret moyen (nat par jeton) | 0,00786 | 0,00738 | |
| Écart avec Strata | | −0,0005 [−0,0022 ; 0,0019] | 0,002 |
| Jetons que le juge aurait choisis | 96,8 % | 97,3 % | |
| Écart avec Strata, en points | | +0,53 [−0,04 ; 1,02] | −1 |
| Questions justes, sur 54 | 51 | 53 | 1 de moins |

Les mesures tiennent dans les marges, celle du regret de justesse. Les chiffres sont dans [`donnees/justesse-2026-12-31-six-bits.json`](donnees/justesse-2026-12-31-six-bits.json).
