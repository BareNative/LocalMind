# 0108. Étaler la récurrence GDP sur les sous-groupes du GPU

- **Statut** : proposée
- **Date** : 2026-12-27
- **Tickets et PR liés** : #403 ; complète l'[ADR 0107](0107-prendre-ensemble-les-jetons-d-un-prompt-dans-les-programmes.md) et l'[ADR 0084](0084-lire-avant-d-additionner.md)

## Contexte

`gdp_recur.comp` donne une ligne de la mémoire à une invocation, qui ajoute l'une après l'autre les 128 valeurs de chaque clé. Mistral 5 Nano a 1 536 lignes
par couche : la carte est occupée au cinquième, et chaque invocation attend ses propres sommes. La mémoire entière est en plus relue et réécrite à chaque mise à jour
de chaque jeton. Prendre les jetons ensemble (ADR 0107) n'y change rien : 40 µs par jeton et par couche, 2,66 s pour un prompt de 2 077 jetons.

## Décision

- **`gdp_recur_wide.comp`** confie quatre lignes à un sous-groupe, chaque invocation en portant quelques colonnes. Les sommes passent par `subgroupAdd`, et les lignes
  restent dans les registres du premier au dernier jeton.
- **L'ordre des sommes change, donc des bits aussi.** Il ne dépend ni des jetons pris ensemble ni de leur nombre, un seul compris : une réponse ne dépend pas du
  découpage du prompt.
- **Les formes seules choisissent le shader** : clés d'un multiple du sous-groupe, huit fois au plus, et têtes de valeur d'un multiple de quatre. Il demande un
  sous-groupe de taille connue, et vient donc avec les matrices coopératives (ADR 0099) : `LOCALMIND_NO_COOPMAT=1` retire les deux.
- `gdp_recur.comp` reste, pour les autres cartes et les autres formes.

## Alternatives écartées

- **Garder l'ordre des sommes, les lignes dans la mémoire partagée du groupe** : l'accès à la mémoire serait réglé, pas l'attente des sommes.

## Conséquences

- La récurrence passe de **2,66 à 0,20 s**, la lecture du prompt de **169 à 215 jetons/s** (une course de chaque).
- Contre les noyaux du processeur, sur les dimensions de Nano et trois jetons : sorties identiques, mémoire à 2,5 × 10⁻⁷ près (`tests/GpuStepTests.cpp`).
- Le chemin du processeur a relu les réponses aux trois prompts courts de la charge (765 jetons), blocs de l'ADR 0109 compris. Regret moyen par jeton : **0,0133**,
  contre 0,0132 pour Strata et 0,0127 pour Vulkan avant ces changements ; même choix que lui : 95,2 %, contre 95,0 et 94,8 %. Le pire écart d'un jeton est en
  revanche plus grand : 1,82 (`french-short`), contre 0,97 et 1,06. Trois textes ne remplacent pas la charge complète, qui reste à rejouer.
