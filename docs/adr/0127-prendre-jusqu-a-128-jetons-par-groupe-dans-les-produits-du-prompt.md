# 0127. Prendre jusqu'à 128 jetons par groupe dans les produits d'un prompt

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète l'[ADR 0099](0099-lire-les-prompts-par-matrices-cooperatives.md)

## Contexte

Chronométrées une par une sur la carte, les étapes d'un prompt de 2 077 jetons lui prennent 2,2 s. Les produits par matrices coopératives (ADR 0099) en prennent environ la moitié, avec un débit près de
trois fois inférieur à celui de la sonde qui les avait fait choisir. Un groupe de travail y calculait 16 lignes pour 32 jetons : pour un morceau de 256 jetons, chaque poids était donc lu et converti huit
fois.

## Décision

- **Le nombre de jetons d'un groupe est une constante de spécialisation** de `coopmat_bf16.comp` et `coopmat_fp8.comp` : 32, 64 ou 128.
- **Un morceau est découpé en groupes de 128 jetons, puis de 64, puis de 32 pour ceux qui restent.** Un petit morceau ne paie pas un grand groupe, et aucun groupe ne lit au-delà des entrées rangées.
- **Les bits d'un jeton ne changent pas** : le calcul de ses sommes est le même quel que soit le nombre de ses voisins. `tests/GpuStepTests.cpp` le vérifie pour des morceaux de 1 à 230 jetons.

- **Des produits qui se suivent et lisent les mêmes entrées ne les rangent qu'une fois** : les six projections d'un mixeur rangeaient six fois les mêmes. Toute autre étape entre deux produits fait
  ranger à nouveau.

128 est le plus grand nombre que permet la mémoire partagée déjà exigée (40 Kio) : 32 Kio d'échelles et 8 Kio de résultats.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, mêmes réponses.

| Prompt | Avant (jetons/s) | Après (jetons/s) |
|---|---:|---:|
| Prose, 2 077 jetons | 585 | 679 |
| Code, 2 077 jetons | 584 | 693 |
| Français, 2 077 jetons | 587 | 688 |
| Prose, 11 439 jetons (trois courses) | 544, 542 et 547 | 635, 634 et 641 |

La génération ne change pas.

Le rangement unique a été mesuré à part, par les horodatages de la carte parce que l'ordinateur était chargé : 1,68 et 1,70 s de calcul pour les 2 077 jetons du texte français, contre 1,78 et 1,76 s, soit 3 à 5 %.

## Alternatives écartées

- **64 jetons par groupe partout** : 656 jetons/s sur le texte français, contre 688.
- **128 jetons par groupe partout** : 681 jetons/s, et des lectures au-delà des entrées rangées pour un morceau qui n'en remplit pas le dernier groupe.

## Conséquences

- Quatre pipelines de plus à l'ouverture, et autant pour les programmes qui s'arrêtent à leur drapeau. Un pilote qui en refuse un laisse l'appareil sans ces produits, comme avant.
- Les produits des matrices de nombres entiers gardent leurs groupes de 64 jetons.
