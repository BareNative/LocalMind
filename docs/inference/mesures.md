# Protocole de mesure appariée

[Architecture](README.md) · [Passage à plusieurs backends](evolution.md) · [Enregistrement des routes](routes.md) ·
[Rapports](rapports.md)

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
programme, copies vers les caches) ; le temps passé à écrire les tampons de commandes et les données qu'ils envoient
(`recordingSeconds`), bloqué sur les fences des programmes (`programWaitSeconds`), des experts (`expertWaitSeconds`) ou des soumissions
immédiates (`immediateWaitSeconds`), à recopier les résultats (`readbackSeconds`) ; et `idleSeconds`, le temps entre deux soumissions
pendant lequel rien n'était connu en file. La fin d'un travail n'est vue que quand on l'attend : ce temps mort est une borne
inférieure. `seconds` est la durée totale de ces courses, à laquelle les autres se rapportent. Ces temps ne s'additionnent pas : le temps mort contient
l'enregistrement fait pendant que rien n'était en file.

## Surcoût de l'instrumentation

`--trace-overhead` compare une configuration avec elle-même, spans enregistrés ([ADR 0039](../adr/0039-spans-et-deux-horloges.md)).
Le bras tracé rapporte aussi le chemin critique de sa dernière course (`criticalPath`) : le temps des attentes exposées par
file, et les segments.
