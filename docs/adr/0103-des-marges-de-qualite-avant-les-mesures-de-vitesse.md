# 0103. Juger ce qu'un chemin plus rapide calcule avant de comparer sa vitesse

- **Statut** : proposée
- **Date** : 2026-12-26
- **Tickets et PR liés** : #434, #425, #403 ; suit #194 et l'[ADR 0004](0004-chemin-de-reference-et-egalite-binaire.md)

## Contexte

Le protocole apparié ne donne `adopt` qu'à un chemin qui écrit les mêmes jetons que l'autre. C'est la bonne règle pour une reprise qui ne change aucun
bit, et elle ne dit rien des autres : Vulkan et HIP n'additionnent pas dans le même ordre, et leurs textes se séparent après quelques phrases sans qu'on
sache si l'un vaut moins que l'autre. Un texte différent n'est pas une erreur ; un texte qui a l'air correct n'est pas une preuve.

## Décision

- **Un travail figé**, `tests/data/quality/workload.json` : six prompts (français, anglais, code ; 2 077 et 11 439 jetons), la suite de chacun dans sa source,
  24 questions à réponse courte, le décodage, la révision de référence et les marges. Une empreinte des jetons refuse un autre tokenizer.
- **Les mêmes jetons donnés aux deux bras.** La référence répond, puis les deux relisent sa réponse et la suite du texte, jeton par jeton. Comparer
  deux textes qui ont divergé ne mesurerait que la divergence.
- **Ce qui est exigé dépend de ce qui change** : les mêmes bits quand aucun réglage ne touche l'arithmétique ; les mêmes jetons quand seul le drafter change ; sinon
  les marges.
- **Les marges sont dans le fichier, écrites avant les essais.** Le programme n'en propose pas d'autre. Les changer demande une nouvelle version du fichier
  et une ADR.
- **Un passage partiel n'est jamais une réussite** : le verdict est `incomplete` dès qu'un prompt ou les questions manquent.
- **Un chemin qui passe par les marges reste à part** de ceux qui écrivent les mêmes jetons (`sameAnswers`) : son gain de vitesse n'est pas celui du même travail.

| Marge | Valeur |
|---|---|
| Divergence moyenne de la référence au candidat, par position | 0,01 nat |
| 99e centile de cette divergence | 0,2 nat |
| Positions où les deux préfèrent le même jeton | au moins 97 % |
| Hausse de la perte sur les textes de la source | 0,01 nat par jeton |
| Hausse de la divergence moyenne, des prompts courts aux longs | 0,01 nat |
| Questions perdues, moins les questions gagnées | 1 |

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, `--vram 26 --expert-ram 26`, référence Vulkan, prompts de 2 077 jetons, sans les questions (donc au mieux `incomplete`) :

| Candidat | Positions aux mêmes bits | Divergence moyenne | p99 | Même choix | Hausse de la perte | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Vulkan, prompts lus par 32 jetons | 765 sur 765 | 0 | 0 | 100 % | 0 | aucune marge dépassée |
| HIP, à `bd575d5` | 0 sur 765 | 0,0139 | 0,114 | 95,6 % | 0,015 | trois marges dépassées, et une autre réponse depuis le point de reprise |

HIP est un chemin que LocalMind propose déjà : il dépasse de peu des marges écrites avant de le mesurer. Son point de reprise tient à ce que le processeur calcule les experts
que la carte n'a pas : le partage dépend du cache, et les bits avec lui ([ADR 0035](0035-generation-gloutonne-et-etat-du-cache-d-experts.md)). La suite des résultats est dans
[qualite.md](../inference/qualite.md#résultats).

## Alternatives écartées

- **Relever les marges après ces mesures**, pour que deux chemins déjà acceptés passent : la barre serait tracée autour de la flèche. Le relèvement se
  discutera à part, avec ces chiffres.
- **Faire lire la suite du texte juste après le prompt** : la première version le faisait. Le modèle s'attend à raisonner d'abord ; sur `french-short`, entre
  le processeur et Vulkan, la divergence y était de 0,340 nat contre 0,018 sur la réponse de la référence. Un raisonnement vide (`[THINK][/THINK]`) est
  maintenant donné avant, sans être jugé.
- **Comparer les textes par un score de ressemblance** : il ne dit pas lequel est moins bon.
- **Un grand jeu de questions public** : des heures par essai, et le modèle peut l'avoir appris.

## Conséquences

- Un essai complet charge le modèle deux fois et garde en mémoire les logits de la référence, environ 256 Mio par prompt.
- 24 questions ne voient que les grosses pertes : la marge d'une question n'est pas une mesure fine de la qualité. La divergence l'est davantage.
- Les textes viennent du dépôt (documentation, messages de commit, code) : les marges ne disent rien des autres langues ni des autres genres.
