# Enregistrement des routes d'experts

[Architecture](README.md) · [Passage à plusieurs backends](evolution.md) · [ADR 0040](../adr/0040-enregistrer-les-routes-et-rejouer-les-decisions.md)

Format `localmind.routes`, version 1, écrit par [lm.routes](../../src/core/Routes.cppm) et partagé avec les expériences
disque de #174. Des lignes JSON : la première décrit l'état de départ, chacune des suivantes un événement, dans l'ordre.
Aucune ne contient de prompt, d'id de jeton ni de poids. La suite des experts choisis dépend tout de même du texte : ne pas
publier l'enregistrement d'une conversation privée.

Une **clé** désigne un expert : `couche × experts + expert`, la couche étant comptée parmi les mélanges d'experts du tronc.
Les experts du drafter ne sont pas mis en cache et ne sont pas enregistrés. `-1` : personne.

## Départ

| Champ | Contenu |
|---|---|
| `format`, `version` | `localmind.routes`, 1 |
| `model` | `layers`, `experts`, `expertsPerToken`, `expertBytes` (poids d'un expert) |
| `cache` | cache de la carte : `slots` (0 : aucun), `used`, `drawn` (tirages déjà faits), `owners` (clé de chaque emplacement) |
| `arena` | arène en mémoire système : `slots` (0 : aucune), `used`, `drawn`, `experts` (clé de chaque emplacement) |
| `usage` | par clé, combien de fois l'expert a été choisi |
| `prior` | par clé, le poids du profil d'usage ; vide sans profil |
| `extents` | par clé, `[fichier, position, octets]` de ses poids, le fichier étant son rang parmi les fragments ; vide sans arène |

## Événements

Chacun porte `e` (sa nature) et `t`, les secondes depuis le départ, qui ne servent à aucune décision.

| `e` | Champs | Sens |
|---|---|---|
| `lookup` | `p` position du jeton, `l` couche, `x` experts choisis par le routeur, du meilleur au moins bon, `h` rangs dans `x` de ceux que la carte tient | La carte tient `h` ; le processeur calcule les autres, ou la carte les lit dans l'arène (ADR 0101) |
| `admit` | `p`, `l`, `x`, `m` rangs manquants, `b` remplacements encore permis, `k` liste de `[emplacement, clé, clé évincée]` | Les experts manqués proposés au cache |
| `together` | `x` clés, `b` nombre permis, `k` liste de `[emplacement, clé, clé évincée]` | Les experts manqués de tout un prompt proposés ensemble au cache (ADR 0102) |
| `use` | `l`, `x`, parfois `recent` ou `generated` | Les experts de `x` comptent comme utilisés ; `recent` : par un jeton généré, dont l'usage pèse plus (ADR 0113) ; `generated` : par un jeton généré, dont l'usage ne pèse pas plus |
| `age` | | Le poids des usages récents est divisé par deux |
| `arena` | `k` clés demandées, `r` liste de `[emplacement, clé, clé évincée]` | Une demande à l'arène et ce qu'elle a dû lire |
| `exchange` | `k` : `[clé, clé évincée]` | Un expert de l'arène a pris un emplacement de la carte, et celui qui l'occupait a pris sa place dans l'arène (`-1` : personne ; ADR 0101) |
| `resize` | `n` : nombre d'emplacements | Le cache de la carte a désormais `n` emplacements : ceux ajoutés sont libres, les experts de ceux retirés sont oubliés (ADR 0135) |
| `put` | `k` clés | Experts mis dans des emplacements libres de la carte avant qu'on les demande |
| `forget` | | Le cache de la carte est vidé |
| `restart` | `forget` | Retour à l'état d'un chargement (`Engine::restartCaches`) |

## Suivre des routes

Avec un cache partiel sur la carte, deux générations libres ne demandent pas les mêmes experts (ADR 0035).
`routes::FixedRoutes` impose au routeur les experts d'un enregistrement, à la même position et à la même couche (la dernière
route enregistrée l'emporte) ; les poids du mélange restent ceux des logits courants. La charge de deux courses est alors la
même, quels que soient leurs caches ou leur arithmétique. L'accord compte ce que le routeur aurait choisi : `lookups`,
`sameOrder`, `sameExperts`, `sharedExperts`, et `unknown` pour les positions que l'enregistrement n'a pas.

Un programme de jeton entier route sur la carte. Avec Vulkan, il suit les routes imposées : elles lui sont envoyées, et son
routeur ne fait plus que trouver leur place et leur poids. Il renvoie ses logits, dont l'hôte tire le choix qu'il aurait fait. Le chemin mesuré est
ainsi celui d'une génération libre. Les autres API (HIP, CUDA, Metal, Direct3D 12) n'enchaînent pas les jetons avec des routes
imposées, ni Vulkan aux positions que l'enregistrement n'a pas en entier : leurs temps ne se comparent qu'entre deux courses
qui suivent des routes.

```
localmind --run <modèle> --prompt <texte> --temperature 0 --cpu --record-routes routes.jsonl
localmind --run <modèle> --prompt <texte> --temperature 0 --follow-routes routes.jsonl
localmind --replay-routes routes.jsonl
```

## Rejeu

`routes::replay` applique les événements à la politique de cache de la version courante
([lm.expertcache](../../src/core/ExpertCache.cppm)) et à une arène tenue comme [lm.experts](../../src/core/ExpertStore.cppm)
la tient, compare chaque décision à la décision enregistrée et compte les succès, les envois, les évictions et les lectures.
Aucune carte ni aucun poids n'est nécessaire. Le rejeu suppose que les lectures d'une demande sont finies avant la suivante,
ce que le moteur garantit.

### Ce que le meilleur cache aurait manqué

Le rejeu calcule aussi le nombre d'experts qu'aurait manqués un cache du même nombre d'emplacements qui connaîtrait la suite : il se sépare de
l'expert dont le prochain usage est le plus lointain, ou ne garde pas celui qui arrive (Belady), en laissant ceux que la politique recevra avant leur usage. Il prend un expert dès qu'il l'a manqué, sans limite
de copies, et reçoit aussi ceux que la politique reçoit. Aucun choix des experts gardés ne fait mieux ; deviner un expert avant qu'on le demande, si.

| Champ | Sens |
|---|---|
| `misses`, `optimalMisses` | Sur tout l'enregistrement : experts manqués par la politique, et par ce cache |
| `generated` | Les mêmes pour les seuls jetons des réponses, brouillons refusés compris. Chaque réponse part de ce que la politique tenait à son début |

Un enregistrement antérieur au champ `generated` de `use`, et sans `recent`, ne dit pas quels jetons sont des réponses : tout y compte comme un prompt.

Sur un prompt, les jetons d'un même bloc se partagent leurs experts : seuls les chiffres de `generated` disent ce que coûtent les experts absents.

Mistral 5 Nano, Radeon AI PRO R9700, 6 932 emplacements pour 14 336 experts, réponses de 256 jetons, le 31 décembre 2026, une course par texte. Par
jeton calculé :

| Texte | Politique | Meilleur cache possible |
|---|---:|---:|
| `prose-short` | 12,8 | 8,4 |
| `code-short` | 11,2 | 6,5 |
| `french-short` | 16,1 | 9,2 |
| `prose-long` | 12,0 | 7,3 |
| `code-long` | 18,6 | 10,2 |
| `french-long` | 16,1 | 8,6 |

Un expert absent coûte environ 0,13 ms à cette carte. Connaître l'avenir ferait donc gagner 0,6 à 1,1 ms par jeton calculé, et aucune politique ne le
connaît. Permettre 48 remplacements par jeton au lieu de 24 retire 2 à 10 % des experts absents dans un rejeu simulé, mais ne change pas le débit
mesuré, 96 non plus (six textes, deux courses chacun : +0,0 et +0,7 %, moins que l'écart entre deux courses pareilles).
