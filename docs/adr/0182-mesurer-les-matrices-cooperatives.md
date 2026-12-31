# 0182. Mesurer les matrices coopératives avant de les employer

- **Statut** : proposée
- **Date** : 2026-12-31
- **Tickets et PR liés** : #493 ; suit l'[ADR 0170](0170-choisir-chaque-optimisation-selon-le-materiel.md), précise l'[ADR 0128](0128-calculer-les-experts-d-un-prompt-par-les-matrices-cooperatives.md)

## Contexte

Les matrices coopératives servaient dès que le pilote annonçait l'extension avec les types voulus. L'extension dit ce qui peut tourner, pas ce qui est plus rapide : un pilote peut les émuler. Toutes nos mesures viennent d'une seule carte, où elles gagnent largement.

L'ouverture d'un périphérique chronomètre déjà, pour d'autres choix, les produits par matrices coopératives et ceux qu'ils remplacent, sans les comparer.

## Décision

- **Ces deux temps sont comparés**, sur les mêmes matrices BF16 et FP8, pour le même nombre de jetons. En face des matrices coopératives : la plus rapide des tuiles et des produits jeton par jeton.
- **Elles sont abandonnées si elles prennent plus d'une fois et demie ce temps.** Le périphérique est alors dans l'état que donne `LOCALMIND_NO_COOPMAT=1`, experts et récurrence compris.
- **La mesure vaut pour tout le processus**, comme celle de l'[ADR 0179](0179-choisir-la-recurrence-etalee-sans-les-matrices-cooperatives.md) : les deux arithmétiques ne donnent pas les mêmes bits, et tous les moteurs du processus doivent répondre pareil. Pour la même raison, la marge est large.
- `LOCALMIND_NO_COOPMAT=1` les retire sans mesure, `0` les garde quoi que dise la mesure. `description()` donne la voie prise (`cooperativeMatrices`) et les deux temps (`matricesMeasured`).

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano : les produits de 32 jetons par les deux matrices d'essai prennent 0,065 ms avec les matrices coopératives, 2,3 à 2,9 ms sans elles, sur trois ouvertures. Les matrices restent employées, et les réponses sont les mêmes qu'avant. En inversant le test à la main, toutes les suites passent sur la carte, et le modèle réel répond ; son premier jeton passe de 1,3 à 7,7 s sur 2 077 jetons.

Aucune carte où elles seraient plus lentes n'a été essayée.

## Alternatives écartées

- **Décider séparément pour les experts et la récurrence** : deux mesures de plus à chaque ouverture, pour une situation que personne n'a encore vue.
- **Une marge étroite** : près de l'égalité, les réponses changeraient d'un lancement à l'autre.

## Conséquences

- Une carte qui ne ralentit que les produits d'experts par ces matrices n'est pas reconnue.
- Les cartes logicielles gardent ce que le pilote déclare : leurs temps ne disent rien d'une carte.
