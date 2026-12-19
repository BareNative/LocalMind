# 0009. Annuler les tokens refusés en restaurant une copie des mémoires récurrentes

- **Statut** : proposée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #2, #46

## Contexte

La prédiction multi-tokens vérifie plusieurs tokens proposés dans une seule passe du tronc, puis doit oublier ceux qu'elle
refuse. Les caches d'attention ne font que grandir : on peut les couper à n'importe quelle position. Les mémoires des
couches GDP sont récurrentes (décroissance puis trois écritures par la règle delta à chaque token) : elles ne reculent pas.
On ne sait qu'après la passe combien de tokens sont gardés.

## Décision

Pendant une passe de plusieurs tokens, chaque couche GDP copie sa mémoire et l'état de sa convolution après chaque token,
sauf le dernier (dont l'état est l'état courant). Annuler revient à recopier la copie du dernier token gardé, à couper les
caches d'attention et à reprendre l'état caché du drafter à cette position. Le premier token d'une passe est toujours gardé :
il a déjà été choisi.

Le cache d'experts du GPU et le profil d'usage des experts ne sont pas restaurés : ils ne font pas partie de l'état du
modèle.

## Alternatives écartées

- **Inverser les mises à jour** : la décroissance fait perdre des bits, l'inverse ne redonne pas l'état au bit près (ADR 0004).
- **Une seule copie avant la passe, puis relire les tokens gardés** : relire coûte une passe de plus pour chaque refus, ce
  qui annule le gain recherché.
- **Ne calculer les mémoires qu'après le verdict** : le verdict demande les logits, qui demandent les mémoires.

## Conséquences

Jusqu'à trois copies d'une trentaine de Mio par passe, faites même quand tout est accepté. Sur la machine de développement,
revenir en arrière prend 4 ms, contre 75 ms pour un token sur le GPU et 310 ms sur le processeur.
