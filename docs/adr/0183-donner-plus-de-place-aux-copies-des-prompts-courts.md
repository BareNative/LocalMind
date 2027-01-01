# 0183. Donner plus de place aux copies des prompts courts

- **Statut** : proposée
- **Date** : 2026-12-31
- **Tickets et PR liés** : #403 ; prolonge l'[ADR 0168](0168-copier-les-experts-choisis-des-que-le-routeur-a-repondu.md) et l'[ADR 0125](0125-copier-d-avance-les-experts-probables-du-bloc-suivant.md)

## Contexte

Une question courte est l'usage le plus courant, et le seul où Strata répondait encore plus tôt : 0,17 s contre 0,21 pour 21 à 26 jetons, 0,74 contre 0,77 pour 343 à 423. Presque tout ce temps passe à lire par le bus les experts absents de la carte.

- **Les moteurs de copie manquaient de place.** Elle était proportionnelle au nombre de jetons du morceau : cinq places par bloc pour 24 jetons, quand 20 à 30 experts manquent. Les autres étaient lus en place par les noyaux, plus tard. Or les jetons d'un long prompt partagent leurs experts, ceux d'un court beaucoup moins.
- **Avant le dernier jeton, jusqu'à 256 experts du prompt entraient dans le cache**, quelle que soit sa longueur. La réponse attendait ces échanges, 21 ms en moyenne.

## Décision

- **La place suit la racine carrée du nombre de jetons**, jusqu'à la moitié du tout. Au-delà d'un demi-morceau, rien ne change.
- **Le nombre d'experts devinés ne change pas** : il suit toujours le temps que laissent les programmes.
- **Un expert au plus entre dans le cache pour huit jetons lus**, et 256 au plus, comme avant à partir de 2 048 jetons.

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, API compatible OpenAI, 10 prompts de chaque longueur, 60 jetons de réponse. Médiane du délai avant le premier texte, trois tours en alternance ; Strata, un tour :

| Prompt | Avant | Après | Strata |
|---|---:|---:|---:|
| 21 à 26 jetons | 0,207 à 0,212 s | 0,181 à 0,184 s | 0,172 s |
| 343 à 423 jetons | 0,764 à 0,782 s | 0,700 à 0,718 s | 0,740 s |

La génération qui suit garde son débit (93 et 109 jetons/s). À 2 077 et 11 439 jetons, l'écart est dans le bruit, et les réponses sont les mêmes.

## Alternatives écartées

- **Toute la place, quel que soit le prompt** : pas mieux pour la lecture, et 4 à 5 % de débit en moins ensuite, car ces places sont reprises au cache.
- **Deviner plus d'experts** : 30 au lieu de 2 pour 24 jetons, le premier texte arrive 80 ms plus tard. La plupart sont copiés pour rien.
- **Ne plus rien admettre après un prompt** : autant gagné sur les courts, mais environ 1 % de débit perdu après les longs.

## Conséquences

- Sur une carte sans moteurs de copie, la même règle s'applique ; elle n'y a pas été mesurée.
- La racine carrée et le huitième viennent d'une seule machine.
