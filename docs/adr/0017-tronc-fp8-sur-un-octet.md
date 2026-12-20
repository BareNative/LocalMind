# 0017. Garder les matrices FP8 du tronc sur un octet par poids

- **Statut** : proposée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #7, #114, #115

## Contexte

Les matrices accompagnées d'échelles (`qscale_weight`) sont des poids latents : le modèle s'exécute avec leur arrondi FP8
E4M3, sous une échelle par groupe de 32 entrées de chaque ligne. LocalMind calculait cet arrondi au chargement mais le gardait
en BF16, deux octets par poids, en mémoire comme en VRAM. Sur Mistral 5 Nano, ces 112 matrices pèsent 2,43 Gio en BF16 et
sont relues à chaque token. Toutes leurs échelles sont des puissances de 2 (`use_ue8m0_for_qscales`).

## Décision

Nous gardons ces matrices sous la forme d'un code E4M3 par poids, suivi d'un octet par groupe de 32 : le champ exposant de
l'échelle en float (0 : le groupe est nul). C'est la même forme sur le CPU et sur le GPU.

- Le produit sur ce format partage sa réduction avec le produit BF16 (CPU), ou en reprend les paires, l'ordre et
  l'expression (shader `matvec_fp8.comp`) : sur les mêmes poids, les bits sont les mêmes. Les deux shaders accumulent dans des
  variables `precise`, pour qu'un pilote ne puisse pas réordonner ou fusionner l'un et pas l'autre.
- Une échelle qui n'est pas une puissance de 2 ne tient pas dans un octet : le chargement échoue avec un message, au lieu
  d'arrondir l'échelle.
- Le stockage BF16 reste dans le moteur (`LoadOptions::packedTrunk = false`) comme référence des scénarios (ADR 0004). Il n'a
  pas d'option en ligne de commande, puisqu'il ne change aucune sortie.

## Alternatives écartées

- **Garder le BF16 pour toute échelle quelconque** : un troisième chemin, qu'aucun checkpoint de la famille n'emprunte et
  qu'aucun test sur le vrai modèle ne couvrirait.
- **Décoder les codes par une table** : une lecture mémoire de plus par poids, alors que l'exposant et la mantisse d'un E4M3
  se déplacent tels quels dans un float.
- **Stockage 8 bits des shaders** (`VK_KHR_8bit_storage`) : une exigence de plus pour le pilote, sans nécessité, les octets se
  lisant dans des mots de 32 bits.
- **Dérouler en BF16 à la copie vers le GPU** : économise la RAM mais ni la VRAM ni les octets lus par token.

## Conséquences

Mesuré sur Mistral 5 Nano avec une Radeon AI PRO R9700 (RADV) : les matrices en VRAM (tronc et tête) passent de 7 992 Mio à
6 853 Mio, soit 1 139 Mio de moins, rendus au cache d'experts ; les logits sont identiques bit à bit, token par token et par
bloc (scénario « The packed trunk of the real model gives the logits of the BF16 one »). Le CPU y gagne la même mémoire.

Sur une matrice de 12 288 × 3 072 (meilleur de 40 passes), le produit prend 1,1 ms contre 1,35 ms en BF16 sur un Ryzen 9
3900X (AVX2), et environ 0,25 ms contre 0,27 ms sur la R9700, mesures GPU bruitées : le décodage ne coûte rien de visible.

`precise` a un effet : le produit BF16 sur GPU n'a plus tout à fait les mêmes derniers bits qu'avant (la garantie porte sur les
deux formats entre eux, pas sur l'ancien shader). Sur le vrai modèle, cela peut déplacer un quasi ex æquo. Le scénario « Long
context and prompt chunks with the real model » le montre avec le GPU : la lecture token par token et la lecture par blocs ne
calculent pas forcément les mêmes experts sur la carte, dont les résultats diffèrent un peu de ceux du CPU, et la génération
gloutonne peut alors différer selon la taille du cache d'experts. Avec 7 230 experts en cache, le cinquième token diffère ;
`develop` avec le seul ajout de `precise` au shader BF16 donne les mêmes tokens que le tronc compact.

Le planificateur supposait déjà cette taille pour le tronc ; il la compte maintenant aussi pour la tête MTP.
