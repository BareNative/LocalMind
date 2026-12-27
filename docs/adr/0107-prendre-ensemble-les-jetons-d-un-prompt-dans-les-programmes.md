# 0107. Prendre ensemble les jetons d'un prompt dans les programmes du GPU

- **Statut** : proposée
- **Date** : 2026-12-27
- **Tickets et PR liés** : #403, #426, #432 ; complète l'[ADR 0084](0084-lire-avant-d-additionner.md)

## Contexte

Un programme de la carte prenait déjà 32 jetons à la fois, mais ne partageait entre eux que les produits de matrices. La récurrence des mélangeurs GDP
et l'attention creuse prenaient les jetons un par un, avec une attente entre deux étapes de chacun.

Temps de la carte par type d'étape, mesuré par ses propres horodatages (Mistral 5 Nano, prompt de 2 077 jetons, Radeon AI PRO R9700, RADV, une course
de 15,9 s) :

| Étape | Temps |
|---|---:|
| Experts groupés | 3,60 s |
| Attention creuse | 2,95 s |
| Récurrence GDP | 2,66 s |
| Produits du tronc | 2,07 s |
| Normes | 0,77 s |
| Le reste | 0,75 s |

Une attention prend 177 µs par jeton. L'une de ses trois passes n'a que 16 invocations, une par tête, chacune sur 2 048 positions : la carte est presque vide.

## Décision

- **Les trois étapes d'un mélangeur prennent plusieurs jetons** (`gdpConvolve`, `gdpRecur`, `gdpGate`). Une ligne de la mémoire ne dépend que d'elle-même :
  l'invocation qui la porte passe d'un jeton au suivant sans attendre les autres. Un backend dont les noyaux n'en prennent qu'un les reçoit l'un après
  l'autre (`Program::alone`).
- **`Program::abreast(n)`** dit que les `n` dernières étapes, d'un même genre, ne partagent rien de ce qu'elles écrivent. Vulkan enregistre alors leur première
  passe pour tous les jetons, puis la deuxième : une attente entre deux passes, et non entre deux passes de chaque jeton. Les accès déclarés sont vérifiés comme avant.
- **Chaque jeton d'un morceau a son brouillon** dans l'attention et dans les normes. Toutes les clés du morceau sont dans le cache avant la première recherche, et
  un jeton ne regarde que les positions jusqu'à la sienne : l'attention reste causale.

Aucun bit ne change.

## Alternatives écartées

- **Laisser l'enregistrement trouver seul ce qui peut aller ensemble** : il comparerait chaque étape à toutes celles d'avant. Le moteur le sait déjà.

## Conséquences

- Même prompt, même texte : **127 → 169 jetons/s** en lecture ; l'attention creuse passe de 3,7 à 0,87 s. Une course de chaque, écart très au-delà du bruit.
- La récurrence, elle, ne gagne presque rien : elle est limitée par ses propres sommes (ADR 0108).
- Le brouillon de l'attention passe d'un exemplaire à un par jeton du morceau, environ 9 Mo pour 32 jetons.
- HIP, CUDA, Metal et Direct3D 12 gardent leur vitesse : leurs noyaux prennent encore un jeton.
