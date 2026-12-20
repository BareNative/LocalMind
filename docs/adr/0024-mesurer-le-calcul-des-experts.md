# 0024. Mesurer le débit auquel le processeur calcule les experts

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #68

## Contexte

Le planificateur estimait le temps d'un expert absent de la VRAM comme le temps de lire ses poids, au débit de la mémoire.
Or le processeur les calcule bien moins vite qu'il ne les lit. Sur un i7-8700 avec une RTX 4060 Ti (Windows, MSVC), la
mémoire donne 23 Go/s et les produits flottants des experts 2,0 Go/s. Pour Mistral 5 Nano, l'estimation était de 9,7
tokens/s pour 2,1 mesurés.

## Décision

Une sonde de plus (`hw::benchExperts`) calcule des experts de la taille de ceux de Mistral 5 Nano avec les produits du
moteur, quatre à la fois sur tous ses threads. Le planificateur compte les experts calculés par le CPU à ce débit, borné par
celui de la mémoire. Un expert absent de la VRAM est compté calculé par le CPU, jamais envoyé par le lien PCIe, comme le
moteur le fait. Sans mesure, il suppose 0,5 Go/s par cœur.

## Alternatives écartées

- **Déduire le débit de la mémoire par un facteur** : il dépend du jeu d'instructions et du compilateur autant que de la
  mémoire.
- **Mesurer pendant la première génération** : le plan sert à choisir un modèle avant de l'avoir chargé ou téléchargé.
- **Mesurer de même les noyaux du GPU** : les débits effectifs du tronc dépendent des programmes du moteur plus que d'un
  produit isolé ; la valeur supposée reste.

## Conséquences

`--bench` dure un peu plus longtemps, et des mesures enregistrées sans ce débit sont signalées comme incomplètes. L'estimation
reste optimiste (4,4 tokens/s au lieu de 2,1 sur la machine ci-dessus) : le débit du GPU y est supposé, et les attentes entre
les niveaux ne sont pas comptées.
