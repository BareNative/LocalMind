# 0047. Mesurer des liens orientés, par taille et sous charge

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #174, #194, #196

## Contexte

La sonde ne gardait qu'un débit par sens, le meilleur de quatre copies de 256 Mio au repos. Un placement qui déplace des
tranches d'activation ou un expert pendant que le processeur calcule et que le SSD lit n'y trouve rien.

## Décision

- Un lien va d'un domaine mémoire du catalogue (ADR 0044) vers un autre, sous une charge : repos, fils du processeur qui
  déplacent de la mémoire, lectures du disque des modèles, trafic inverse sur une seconde file.
- Il garde la médiane et le 95e centile du temps de soumission à la fin, pour 4 Kio, 16 Kio, 256 Kio, un expert de
  Mistral 5 Nano et 64 Mio.
- Un motif envoyé puis relu à l'identique le dit vérifié.
- Entre deux cartes, la seule route est le relais par l'hôte, composée des deux liens mesurés ; elle n'est vérifiée que
  si les deux le sont.
- Ce qui n'est pas mesuré est inconnu : ni le sens inverse ni le repos ne le remplacent.
- Le port racine et le nœud NUMA de chaque carte entrent dans l'inventaire.
- La forme JSON des liens, enregistrée avec les mesures, est celle que #174 reprend.

## Alternatives écartées

- **Déduire le lien du débit théorique PCIe** : une fente plus étroite que la carte ou un port partagé n'y paraissent pas.
- **Supposer le transfert direct entre cartes** : aucune interface ne le garantit ici (#210).

## Conséquences

La sonde dure plus longtemps. Le calcul concurrent mesuré est celui du processeur ; celui du GPU ne l'est pas encore. Le
planificateur ne lit que le débit montant : les routes serviront au placement sur plusieurs cartes (#205).
