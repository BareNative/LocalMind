# 0046. Évaluer chaque accélérateur avant d'en choisir un

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #194, #196

## Contexte

Le planificateur gardait la carte de plus grande mémoire avant tout placement : une carte pleine ou une seconde carte
disparaissaient sans un mot. La façade la retrouvait par son nom, et la mesure du lien d'une carte valait pour toute autre.

## Décision

- Le planificateur décrit un candidat par accélérateur utilisable du catalogue (ADR 0044), du plus au moins de mémoire,
  puis le processeur seul, et place le modèle sur chacun.
- Le choix reste celui d'avant tant que le modèle tient et que la carte garde une part de ce que chaque token lit. Sinon
  le suivant qui le fait, puis le premier candidat où le modèle tient.
- La mémoire unifiée est celle du candidat : une carte dédiée ne le devient pas parce qu'un adaptateur intégré l'accompagne.
- La mesure du lien porte l'identité et le nom de la carte mesurée. Une ancienne mesure sans identité est périmée.
- La façade désigne les cartes par leur indice de la session, dit celles qui ne servent pas et pourquoi.

## Alternatives écartées

- **Choisir la carte la plus rapide d'après les estimations** : le débit de calcul d'une carte n'est pas encore mesuré ;
  c'est l'objet de #208.
- **Garder la carte pleine en comptant sa mémoire totale** : le plan ne tiendrait pas.

## Conséquences

Après la mise à jour, le lien PCIe est à mesurer de nouveau. Les deux cartes d'une machine ne sont pas employées
ensemble (#205).
