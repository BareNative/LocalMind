# 0121. Charger une fois par tête ce que ses valeurs pondérées partagent

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #408 ; prolonge les ADR 0084 et 0115

## Contexte

La dernière étape de l'attention creuse additionne les valeurs des positions retenues, chacune par son poids. Chaque invocation chargeait pour chaque position le poids, l'indice, l'échelle et ses codes, les
deux derniers à une adresse que l'indice donne : deux attentes de la mémoire par lot de 16 positions. Or les 64 invocations d'une tête ont besoin des mêmes poids, indices et échelles.

## Décision

- **Un groupe de travail ne traite qu'une tête** et charge ces trois tableaux une seule fois, par tranches de 256 positions, dans sa mémoire partagée. Il ne reste à chaque invocation que ses codes.
- **L'ordre des sommes ne change pas**, donc aucun bit.
- **256 positions par tranche** : avec le reste du shader, on reste sous les 16 Kio de mémoire partagée que tout périphérique Vulkan garantit.

## Mesures

Mistral 5 Nano, Radeon AI PRO R9700, passes de deux jetons avec le drafter et `wholeTrunk`, temps lu par les horodatages de la carte.

| | Avant | Après |
|---|---:|---:|
| Étape, pour deux jetons | 163 µs | 124 µs |
| Les huit couches d'attention d'une passe | 1,30 ms | 0,99 ms |
| Passe entière | 18,57 ms | 18,24 ms |

Les textes générés sont les mêmes sur les trois prompts de mesure, avec et sans `wholeTrunk`. Sur la génération entière, le gain (moins de 2 %) est de l'ordre du bruit d'une course à l'autre.

## Alternatives écartées

- **Des lots plus grands sans mémoire partagée** : 188 µs avec 32 positions, 641 µs avec 48 ; les registres manquent.
- **Des tranches de 512 positions** : 122 µs, mais plus de 16 Kio de mémoire partagée.

## Conséquences

- Une tête dont la largeur n'est pas un multiple de 256 laisse des invocations sans travail dans son dernier groupe.
- Seul Vulkan est concerné ; les noyaux des autres périphériques sont les leurs.
