# 0139. Ne réserver que peu de mémoire partagée dans les produits du prompt

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète les ADR [0099](0099-lire-les-prompts-par-matrices-cooperatives.md) et [0127](0127-prendre-jusqu-a-128-jetons-par-groupe-dans-les-produits-du-prompt.md)

## Contexte

Dans la lecture d'un prompt, les matrices FP8 passaient deux fois moins de produits par seconde que les matrices BF16 (environ 7 contre 14 billions), avec presque la même boucle. Le shader gardait en mémoire partagée les échelles de toute une ligne, pour 16 384 colonnes au plus : 32 Kio réservés à chaque groupe de travail, alors que
les matrices de Mistral 5 Nano en ont 3 072 ou 4 096. La carte limite les groupes qu'elle mène de front à ce que sa mémoire partagée peut contenir, sur la foi de la réservation et non de l'usage.

## Décision

- **Les shaders `coopmat_fp8` et `coopmat_int8` tiennent les échelles de 32 blocs de colonnes à la fois**, soit 2 Kio, et les remplacent tous les 1 024 colonnes.
- Les opérations et leur ordre ne changent pas : les bits sont les mêmes. Le nombre de colonnes n'est plus borné par cette réservation.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, avec les moteurs de copie (ADR 0134), sur une machine occupée par ailleurs.

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 11 439 jetons (deux courses) | 1 038 ; 1 033 | 1 079 ; 1 069 |
| Prose, 2 077 jetons | 1 102 | 1 185 |
| Français, 2 077 jetons | 1 099 | 1 171 |
| Code, 2 077 jetons | 1 081 | 1 141 |

Les réponses sont les mêmes.

## Alternatives écartées

- **Appliquer les échelles aux poids plutôt qu'aux sommes** : 0,5 % de mieux avant cette décision, soit le bruit, et d'autres bits.
- **Convertir les codes FP8 à la main plutôt que par le pilote** : aucun gain, avant comme après cette décision.
- **Une taille fixée à la création du pipeline** : une variante de plus par largeur de matrice, pour ne rien gagner sur 2 Kio.

## Conséquences

- La taille d'un tableau partagé se choisit d'après ce qu'elle coûte en groupes menés de front, pas seulement d'après la limite de Vulkan.
