# Protocole de mesure appariée

[Architecture](README.md) · [Passage à plusieurs backends](evolution.md) · [Enregistrement des routes](routes.md) ·
[Rapports](rapports.md)

Pour un autre moteur, ou deux versions de LocalMind, voir [la comparaison par l'API](comparaison.md).

Ce protocole compare deux configurations, A et B, sur une même machine. Il est exécuté par `lm.bench` (`bench::compare`) ;
les statistiques sont dans [lm.paired](../../src/core/Paired.cppm).

```
localmind --benchmark <modèle> [réglages de A] --against <id>=<valeur>   # B : A ainsi changée
localmind --benchmark <modèle> [réglages] --trace-overhead                # B : A tracée
```

## Une course seule

`--run` rapporte, avec les compteurs du moteur, ce que l'appelant a attendu. Il ne compare rien et ne remplace pas le
protocole ci-dessous.

| Champ | Contenu |
|---|---|
| `loadSeconds` | chargement du modèle et remplissage des caches d'experts, à part de la génération |
| `caller.firstTokenSeconds` | de la demande au premier jeton, lecture du prompt comprise |
| `caller.tokenGapSeconds` | nombre, p50, p95, p99 et maximum des écarts entre deux jetons |
| `caller.cpuSeconds` | temps processeur du programme pendant la génération |
| `caller.peakRamBytes` | plus grand ensemble résident pendant la génération, échantillonné toutes les 100 ms |

Une figure que la course ne permet pas d'avoir (aucun jeton, un seul) est `null`. Avec le drafter, les jetons arrivent par
rafales : les écarts à l'intérieur d'une rafale sont presque nuls. Sur une mémoire unifiée, l'ensemble résident ne compte
pas forcément les allocations du pilote de la carte. Sous Windows, c'est l'ensemble de travail : la mémoire privée engagée,
plus grande, n'y est pas.

## Déroulement

1. **Démarrage à froid** de chaque configuration, à part : les fichiers du modèle sont retirés du cache de pages
   (`droppedFromPageCache` ; Linux, macOS et Windows, et c'est une demande que le système peut ne pas suivre), le modèle est chargé,
   puis le premier prompt est lu : `loadSeconds`, `firstTokenSeconds`.
2. **Trois courses de chauffe** par configuration, non mesurées.
3. **Dix paires** au moins (`--pairs`), dans l'ordre A B, B A, A B… : une dérive de la machine pèse sur les deux. Quand les
   deux configurations demandent des chargements différents, **chaque course mesurée** suit un chargement neuf et les mêmes
   courses de chauffe. Sans cela, la configuration qui ouvre une paire, qui venait de tourner, partirait d'un autre état du
   cache d'experts que l'autre moitié de ses courses.
4. Chaque course part du même état des caches (`restartCaches`), à température 0, sur les prompts du niveau (`quick` ou
   `thorough`), plus un prompt avec une image avec `--with-image`.

## Métriques

| Métrique | Définition |
|---|---|
| `firstTokenSeconds` | Médiane, sur les prompts, du délai entre la demande et le premier jeton remis à l'appelant (préfill à chaud compris) |
| `tokenGapP50Seconds`, `tokenGapP95Seconds` | Médiane et 95e centile des écarts entre deux jetons d'une réponse |
| `secondsPerToken` | Temps des réponses entières divisé par les jetons remis |
| `promptTokensPerSecond` | Vitesse de lecture du prompt (préfill à chaud) |
| `usefulTokensPerSecond` | Jetons remis par seconde de réponse entière |

Pour chacune, le rapport donne la médiane de A, celle de B, la médiane des rapports B/A des paires et son intervalle à 95 %
(rééchantillonnage, 10 000 tirages, graine fixe).

La **métrique principale est déclarée avant les courses** : `tokenGapP50Seconds`, ou `secondsPerToken` quand l'une des
configurations a le drafter, dont les jetons arrivent par rafales.

## Verdict

- `reject` : la médiane du rapport d'un garde-fou (`firstTokenSeconds`, et `tokenGapP95Seconds` sans drafter) dépasse 1,05.
- `adopt` : la métrique principale a un rapport médian d'au plus 0,95 et un intervalle entièrement sous 1.
- `inconclusive` : sinon, avec moins de dix paires, ou quand des routes fixées ne couvrent pas toute une course.
- `adopt` n'est jamais donné quand les sorties des deux bras diffèrent, ou qu'un bras n'écrit pas deux fois la même chose
  (`sameOutputs`, `stable`) : ce ne serait pas le même travail fait plus vite.

Un chemin qui change l'arithmétique écrit d'autres jetons sans calculer moins bien : ce qu'il vaut se juge à part, avant sa vitesse, par les
[marges de qualité](qualite.md).

Ces seuils sont la proposition de [evolution.md](evolution.md). `divergences` dit où les sorties de B quittent celles de A :
un gain obtenu avec d'autres jetons n'est pas le même travail.

## Ce qui est gardé

Le résultat est ajouté à `results/<modèle>.paired.json` dans le dossier de données, avec la machine, les pilotes, la
compilation, le modèle et les prompts ; chaque configuration garde ses réglages (`settings`), ce que le chargement a décidé
(`inUse`, dont le placement et la politique numérique) et la description du moteur. `--benchmark-results` dit de chaque
résultat pourquoi il ne s'applique plus.

## Mesuré, compté, estimé

| Figure | Nature |
|---|---|
| Temps et vitesses | Mesurés à l'horloge de l'hôte ; les durées de la carte, à son horloge, ne sont jamais ajoutées à celles de l'hôte |
| `peakRamBytes` | Échantillonné : ensemble résident du processus, toutes les 100 ms |
| `vramBytes` | Compté : ce que le moteur a alloué, pas un pic échantillonné |
| `storageReadBytesPerRun` | Compté : lectures directes dans l'arène ; les pages lues derrière les fichiers mappés ne sont pas vues |
| `draftSecondsPerToken`, `acceptedDraftRate` | Mesuré et compté ; la vérification et le retour arrière ne sont pas chronométrés à part |
| `expectedSeconds` | **Estimé** par le plan de placement, avant de mesurer |

Sur une mémoire unifiée (`unified` dans le contexte), RAM et VRAM sont un seul domaine physique : ne pas les additionner.

## Ce que coûtent les soumissions au périphérique

Avec un GPU, chaque bras rapporte sous `device`, pour ses courses mesurées, ce que les soumissions ont coûté au processeur
hôte : le nombre de programmes, de lots d'experts et de soumissions immédiates (`immediate` : produits et attentions hors
programme, copies vers les caches) ; dans les programmes, celui des lancements de noyaux (`steps`) et des barrières (`barriers`, sous
Vulkan seulement : un flux HIP ou CUDA exécute ses lancements dans l'ordre) ; le temps passé à écrire les tampons de commandes et les données qu'ils envoient
(`recordingSeconds`), bloqué sur les fences des programmes (`programWaitSeconds`), des experts (`expertWaitSeconds`) ou des soumissions
immédiates (`immediateWaitSeconds`), à recopier les résultats (`readbackSeconds`) ; et `idleSeconds`, le temps entre deux soumissions
pendant lequel rien n'était connu en file. La fin d'un travail n'est vue que quand on l'attend : ce temps mort est une borne
inférieure. `seconds` est la durée totale de ces courses, à laquelle les autres se rapportent. Ces temps ne s'additionnent pas : le temps mort contient
l'enregistrement fait pendant que rien n'était en file.

## Surcoût de l'instrumentation

`--trace-overhead` compare une configuration avec elle-même, spans enregistrés ([ADR 0039](../adr/0039-spans-et-deux-horloges.md)).
Le bras tracé rapporte aussi le chemin critique de sa dernière course (`criticalPath`) : le temps des attentes exposées par
file, et les segments.

## Avoir deux fois le même texte

Quand la carte ne tient pas tous les experts, le texte de Mistral 5 Nano change d'une course à l'autre, même à température 0 : un expert calculé par le
processeur n'a pas les bits de la carte, et ce qui décide du partage bouge entre deux courses. Deux choses le font bouger :

- le nombre d'emplacements d'experts, qui suit la mémoire libre de la carte (de 7 195 à 7 221 en quelques minutes sur une R9700) : `--vram <Gio>` le fixe ;
- le profil d'experts, enregistré à chaque course : repartir d'une copie du même dossier de données (`XDG_DATA_HOME` sous Linux).

Avec les deux, deux binaires qui ne changent aucun bit rendent le même texte et manquent les mêmes experts. C'est le contrôle à faire pour une reprise du
moteur qui prétend ne rien changer.

## Chronométrer chaque étape d'un programme Vulkan

`LOCALMIND_STEP_TIMES=1` lit l'horloge de la carte avant et après chaque lancement, et écrit un tableau sur la sortie d'erreur quand le modèle se ferme ([ADR 0188](../adr/0188-chronometrer-chaque-etape-sur-demande.md)) :

```
LOCALMIND_STEP_TIMES=1 localmind --run <owner/name> --prompt "…" --temperature 0 --max-tokens 200 --mtp on
```

Deux tableaux, par programme : ceux qui ont un jalon, donc les passes d'une réponse et les blocs d'un prompt dans le tronc, puis le reste (experts d'un prompt, brouillon). Pour un prompt seul, demandez `--max-tokens 1`. Chaque ligne est une sorte de lancement :

| Colonne | Ce qu'elle dit |
|---|---|
| `launches` | combien par programme |
| `busy us` | pendant combien de temps au moins un d'eux tournait |
| `alone us` | la part de ce temps où rien d'autre ne tournait |
| `empty us` | pendant combien de temps la carte ne faisait rien avant qu'un d'eux commence |
| `GB/s` | les poids lus par seconde de `busy` |

Des lancements se recouvrent : les `busy` ne s'additionnent pas. Seuls les `alone`, le temps à plusieurs et le temps vide font la durée du programme. Un petit produit lancé avec un grand a donc un débit très bas qui ne veut rien dire : c'est le groupe qu'il faut regarder. Les experts d'une passe n'ont pas de débit : la carte seule sait combien elle en a calculé.

Vulkan ne promet pas que l'horloge de début attende la barrière qui précède : RADV le fait. Le rapport compte les lancements qui semblent partir trop tôt ; s'il en signale, `busy` contient une part d'attente sur ce pilote.

**Ces horloges ralentissent la génération** d'environ 11 % sur la Radeon AI PRO R9700 : aucune vitesse ne se publie depuis une telle course.

## Mesurer un noyau : poids dans le cache, et hors du cache

Un modèle lit chaque matrice une fois par jeton, bien après que les caches l'ont oubliée. Une sonde qui répète le même produit lit au
contraire des poids restés dans le cache : elle flatte certains découpages et cache l'effet de la distance entre les lignes.

Les scénarios de vitesse des produits donnent donc **les deux chiffres**. À froid, chaque passe lit une autre copie des mêmes poids, à
tour de rôle, et les copies font plus de 256 Mio ensemble (`tests/Timing.hpp`) : plus que les 64 Mio du dernier cache d'un Ryzen 9 3900X
ou d'une Radeon AI PRO R9700. **C'est le chiffre à froid qui départage deux noyaux** ; celui à chaud dit ce que coûte le calcul seul.

```
LOCALMIND_TEST_TIMING=1 build/localmind_tests --exact "Speed of the expert products"
LOCALMIND_TEST_TIMING=1 build/localmind_tests --exact "Speed of the trunk products over several vectors"
LOCALMIND_TEST_TIMING=1 build/localmind_tests --exact "Speed of a device through each API that drives it"
```

Ryzen 9 3900X et Radeon AI PRO R9700 (RADV, Mesa 26.2.4), le 23 décembre 2026, médiane de trois courses pour la carte :

| Produit | Dans le cache | Hors du cache | Rapport |
|---|---:|---:|---:|
| Processeur, BF16, un vecteur | 67 µs | 132 à 156 µs | × 2,0 à 2,3 |
| Processeur, FP8, un vecteur | 275 à 287 µs | 287 à 297 µs | × 1,0 |
| Processeur, un expert en flottants, un fil | 658 µs | 666 µs | × 1,0 |
| Carte, 20 produits FP8, 768 × 3072 | 226 µs | 290 µs | × 1,3 |
| Carte, 20 produits FP8, 3072 × 3072 | 479 µs | 585 µs | × 1,2 |
| Carte, 20 produits FP8, 8192 × 3072 | 1,00 ms | 1,14 ms | × 1,1 |
| Carte, dix experts, aller et retour | 174 µs | 182 µs | × 1,0 |

Le classement peut s'inverser : sur le processeur, lire 32 vecteurs ensemble ne fait gagner que 11 % en BF16 quand les poids sont dans le
cache, et 2,5 fois quand ils n'y sont pas. Là où le calcul domine (FP8 sur le processeur, un expert), les deux chiffres sont les mêmes.

Les mesures demandent une carte pour elles seules : pendant qu'un autre programme en occupait la mémoire, des produits BF16 ont pris
jusqu'à trente fois plus longtemps.

Ces sondes ne remplacent pas les courses appariées : un produit isolé ne dit rien de ce qu'il déplace dans un programme entier (ADR 0036).

## Garder les essais perdus

Un essai rejeté est écrit là où le prochain lecteur du noyau regardera : dans l'ADR du noyau, avec ses chiffres, sa carte et la raison du rejet.
La ligne `LLM` du shader y renvoie. Un essai sans ADR finit refait.
