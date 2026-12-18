# 0003. Placer les poids sur trois niveaux d'après des mesures

- **Statut** : acceptée
- **Date** : 2026-12-18
- **Tickets et PR liés** : #1

## Contexte

La cible est l'inférence de grands modèles (Mistral 5 Nano : 59 Gio, un mélange d'experts dont chaque token ne lit que
280 des 14 336 experts) sur du matériel courant : un GPU de 16 à 32 Go, la mémoire vive et un SSD. Les fiches techniques
ne disent pas ce qu'une machine fait réellement : un lien PCIe redescend à 2,5 GT/s au repos, une carte se trouve derrière
le commutateur de sa propre carte, un SSD lit autrement par petits blocs que séquentiellement.

## Décision

Le planificateur répartit les poids entre VRAM, RAM et SSD d'après des **mesures** faites sur la machine (lien PCIe, débit
hôte → GPU, copies mémoire sur un cœur et sur tous, lecture directe du SSD par blocs de la taille d'un expert), et non
d'après des fiches. Chaque sonde garde sa meilleure passe : une perturbation ne peut que ralentir une copie. Le tronc et la
tête vont en VRAM ; les experts, qui sont choisis par le routeur, se répartissent entre un cache en VRAM, la RAM et le SSD.

## Alternatives écartées

- **Une table de matériels connus** : elle ne couvre pas une machine inconnue et vieillit avec les pilotes.
- **Tout en mémoire virtuelle, sans plan** : chaque défaut de page du niveau SSD serait subi sans contrôle de la lecture anticipée ni du parallélisme.

## Conséquences

Les sondes font partie du produit (`--probe`, `--bench`) et elles ont un coût au démarrage. Les vitesses annoncées par le
planificateur sont des estimations tirées des débits ; elles seront remplacées par des mesures de bout en bout (#15). Le
taux de réussite du cache d'experts suit aujourd'hui un modèle en loi de puissance, que le profil d'usage mesuré remplacera (#4).
