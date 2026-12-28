# 0122. Charger le drafter à côté d'une carte qui lit tous les experts

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #408 ; remplace, pour ces cartes, la règle de l'[ADR 0010](0010-charger-le-drafter-la-ou-il-accelere.md) que
  l'[ADR 0036](0036-mtp-sur-gpu-mesures-et-seuil.md) gardait

## Contexte

L'ADR 0010 ne charge le drafter que sur le processeur, parce qu'une passe coûtait à la carte autant que ses jetons un par un. Ce n'est plus vrai : la passe est un seul
programme (ADR 0110), une proposition n'est jugée que si elle a des chances d'être acceptée (ADR 0111), et les passes sont enregistrées d'avance (ADR 0118). Sans
`--mtp on`, personne n'en profite.

## Décision

**Le réglage `mtp` à `auto` charge le drafter sur la carte** quand toutes ces conditions sont réunies :

- la carte est dédiée, tient le tronc, et son lien est plus rapide que le calcul des experts par le processeur ;
- tous les experts tiennent dans l'arène que la carte lit (ADR 0114), un quart de la mémoire disponible restant libre ;
- la carte ne tient pas tous les experts, et il lui reste la place de cinq couches d'entre eux à côté du drafter ;
- l'API est Vulkan, seule à juger une passe en un programme.

Ailleurs, rien ne change. `--mtp on` et `--mtp off` l'emportent toujours.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, prompts de 2 077 jetons, 256 jetons générés, `--vram 27`, une course de chaque sorte par texte, horloges laissées au système :

| Texte | Sans drafter (jetons/s) | `auto` (jetons/s) | Gain |
|---|---:|---:|---:|
| Français | 46,1 | 49,0 | 6 % |
| Prose | 46,3 | 54,4 | 17 % |
| Code | 46,6 | 52,8 | 13 % |

Les textes sont identiques avec et sans lui. La lecture du prompt ne change pas (238 à 257 jetons/s). Le cache perd 573 emplacements sur 6 372.

## Alternatives écartées

- **Le charger à côté de toute carte** : sans l'arène entière, une passe va couche par couche, et l'ADR 0025 n'y a mesuré aucun gain.
- **Le charger aussi avec HIP et CUDA** : ils n'ont pas les noyaux à plusieurs jetons de la passe.
- **Mesurer les deux au chargement** : le gain dépend du texte, et la mesure allongerait chaque chargement.

## Conséquences

- La règle s'appuie sur une seule carte mesurée. Une carte dont le lien est à peine plus rapide que le processeur la remplit aussi, sans avoir été essayée.
- Un texte où le drafter se trompe souvent y gagne moins ; aucun des trois n'y perd.
- Le planificateur compte 10 % de vitesse en plus, comme sur le processeur.
- Le moteur ne sait qu'à la fin du chargement si la carte lit vraiment l'arène. Sinon, il écarte le drafter que personne n'a demandé, mais la place prise sur la carte n'est pas rendue.
