# 0106. Demander à un chemin plus rapide d'être aussi juste que Strata

- **Statut** : proposée
- **Date** : 2026-12-27
- **Tickets et PR liés** : #433, #425 ; complète l'[ADR 0103](0103-des-marges-de-qualite-avant-les-mesures-de-vitesse.md)

## Contexte

Les marges de l'ADR 0103 comparent un chemin de LocalMind à un autre. HIP les dépasse face à Vulkan, mais Vulkan les dépasse tout autant face au processeur : elles ne disent pas si l'un ou l'autre
répond moins bien qu'il ne faut. Et rien ne disait ce que vaut Strata, le moteur auquel on se compare : un écart de vitesse avec un moteur dont on ignore la justesse ne se lit pas.

Strata ne rend ni logits ni `logprobs` pour ce modèle. Il ne rend que du texte.

## Décision

- **HIP et Vulkan doivent être aussi justes que Strata.** C'est la condition d'une victoire en vitesse sur lui (`engine_pairs.py summary`). Un verdict ne vaut que face au moteur pour lequel il a été rendu : une victoire de HIP sur Vulkan demande le sien.
- **Un juge que personne ne mesure** : le chemin du processeur de LocalMind, référence de l'arithmétique ([ADR 0004](0004-chemin-de-reference-et-egalite-binaire.md)). Il relit la réponse gloutonne de chaque moteur, jeton par jeton.
- **Le regret** : à chaque position, la log-probabilité du jeton que le juge préfère, moins celle du jeton choisi. Il vaut zéro quand les deux sont d'accord. Un moteur exact a un regret nul partout ; chaque moteur est jugé sur
  son propre texte, donc sans avantage pour LocalMind.
- **Les mêmes demandes pour tous**, par l'API : les six prompts et les 24 questions du travail figé.
- **Trois verdicts.** `pass` si l'intervalle à 95 % tient dans les marges, `fail` si l'écart mesuré les dépasse, `undecided` sinon. Les textes sont rééchantillonnés, pas les positions : celles d'un même texte vont ensemble.

| Marge, du candidat par rapport à Strata | Valeur |
|---|---|
| Hausse du regret moyen | 0,002 nat par jeton |
| Baisse de la part des jetons que le juge aurait choisis | 1 point |
| Questions perdues, moins les gagnées | 1 |

Ces marges ont été écrites avant qu'un seul moteur soit jugé. Celles de l'ADR 0103 restent, sans changement, pour comparer deux réglages de LocalMind.

## Alternatives écartées

- **Relever les marges de l'ADR 0103** : elles comparent des distributions que Strata ne donne pas.
- **Prendre Vulkan pour juge** : il est l'un des candidats.
- **Compter seulement les bonnes réponses** : 24 questions ne voient que les grosses pertes.
- **Lire la perte sur un texte imposé** : Strata n'a pas d'API pour cela.

## Conséquences

- Le juge est lent : il lit chaque prompt une fois, puis chaque réponse un jeton à la fois.
- Une réponse est retraduite en jetons depuis son texte. Un découpage différent de celui du moteur compterait comme un regret, pour tous les moteurs de la même façon.
- Le regret mesure la fidélité au checkpoint publié. Un moteur qui lit une conversion moins précise en a davantage, même si ses réponses restent bonnes.
