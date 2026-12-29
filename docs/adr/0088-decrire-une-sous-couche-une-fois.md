# 0088. Décrire une sous-couche une fois, et la parcourir de deux façons

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #313, #305 ; précise les ADR 0018, 0037 et 0052

## Contexte

Le moteur de Mistral 5 écrit chaque sous-couche trois fois : pour un token sur l'hôte, pour un bloc de tokens, et dans un programme de la carte. La boucle qui parcourt les couches
et le résiduel existe en quatre exemplaires (`readToken`, `forwardChunk`, `tokenOnDevice`, `drafterPass`). Un changement de l'un se reporte à la main dans les autres. Rien ne dit
en un seul endroit ce qu'une sous-couche lit, écrit et garde.

Le fork vLLM de Mistral 5 câble ses blocs une fois, à la construction : une petite description de chaque lecture suffit à son noyau pour savoir ce qu'il a à faire.

## Décision

- **Une couche est décrite par la suite de ses sous-couches.** Une sous-couche dit ce qu'elle lit du résiduel (facteurs, norme), avant quelle écriture, ce qu'elle y écrit, l'état qu'elle garde
  (aucun, récurrent, cache d'attention), et si son activation est déjà arrondie. La description est faite au chargement et ne change plus.
- **Deux parcours la lisent.** L'un calcule sur l'hôte, pour un ou plusieurs tokens. L'autre ajoute des étapes à un programme de la carte. Ils ne connaissent pas les sortes de
  sous-couches : chacune a un noyau d'hôte et un ajout au programme.
- **Le calcul d'un token à la fois sur le processeur reste la référence** (ADR 0004). Un bloc d'un token passe par ses noyaux, pas par ceux des blocs.
- **Le programme de la carte se découpe en segments (ADR 0052) à partir de la même description** : les plages qu'un segment lit et écrit sont celles de ses sous-couches.
- **Aucun bit ne change.** Les scénarios existants passent sans être modifiés, et la génération du vrai modèle garde ses tokens à cache d'experts fixé.

La reprise se fait par étapes, chacune livrable seule :

1. une seule boucle sur l'hôte pour le token et le bloc ;
2. la description, lue par cette boucle ;
3. le programme de la carte, à partir de la même description ;
4. les segments.

Les étapes 2 à 4 suivent #308 et #309 : ces deux changements réécrivent les fonctions que ces étapes déplacent.

## Alternatives écartées

- **Tout reprendre en une fois** : 3 000 lignes changent ensemble, et un écart d'un bit se cherche dans toutes.
- **Faire passer un token seul par le chemin des blocs, et retirer l'autre** : la référence disparaîtrait.
- **Ajouter la description des segments à côté du moteur** : ce serait une description de plus à tenir à jour.

## Conséquences

- Une nouvelle sous-couche demande une description, un noyau de processeur et un shader.
- Le drafter n'a qu'un flux : il garde sa boucle jusqu'à l'étape 2.
- Le moteur dense n'est pas concerné : il a déjà une seule boucle.
